#!/usr/bin/env python3
"""Endpoint-specific cross-model BLISS-PWAS aggregation.

For each endpoint directory under cardiovascular_analysis/endpoint_pwas/<PREFIX>/,
collect per-model per-chromosome BLISS outputs, then compute per protein:

- inverse-variance fixed-effect meta-analysis (beta_fe, se_fe, p_fe)
- DerSimonian-Laird random-effects summaries (beta_re, se_re, p_re)
- dependence-robust ACAT combination of per-model P values (primary inference)
- Cochran Q and I^2 across models
- leave-one-model-out (LOMO) fixed-effect P values; lomo_max_p flags proteins
  whose evidence depends on a single model
- sign consistency across nominally significant models
- registered candidate rule (ACAT FDR<0.05, >=2 models nominal,
  consistency >=0.75)

The six BLISS reference models share endpoint GWAS data and are not
independent studies. Random-effects estimates and I2 therefore describe
cross-model dispersion but their conventional meta-analysis P values are not
used for primary discovery. ACAT combines the model-level P values while
allowing arbitrary dependence; BH is then applied within each prespecified
endpoint family of 5,527 proteins.

Outputs per endpoint:
  <PREFIX>_meta_analysis.tsv        per-protein statistics
  <PREFIX>_candidates.tsv           registered candidate subset
  <PREFIX>_meta_summary.json        headline counts for audit

Usage:
  python3 31_endpoint_pwas_meta_analysis.py <PREFIX> [<PREFIX> ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/home/qiao/biobank/cardiovascular_analysis/endpoint_pwas")
MODELS = ["UKBPPP_EUR", "UKBPPP_AFR", "UKBPPP_ASN", "ARIC_EA", "ARIC_AA", "deCODE"]
NOMINAL_P = 0.05
MIN_MODELS = 2
MIN_CONSISTENCY = 0.75


def acat(pvalues: np.ndarray) -> float:
    """Equal-weight aggregated Cauchy P value, stable in the extreme tail."""
    p = np.asarray(pvalues, dtype=float)
    p = p[np.isfinite(p)]
    if len(p) == 0:
        return np.nan
    p = np.clip(p, 1e-300, 1 - 1e-15)
    if p.min() < 1e-12:
        # Cauchy upper-tail approximation; equal weights reduce to the
        # harmonic mean when one or more component P values are very small.
        return float(np.clip(1.0 / np.mean(1.0 / p), 0.0, 1.0))
    statistic = float(np.mean(np.tan((0.5 - p) * np.pi)))
    return float(np.clip(stats.cauchy.sf(statistic), 0.0, 1.0))


def bh(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted P values for one declared test family."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / (np.arange(len(p)) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def read_model_table(model_dir: Path, prefix: str) -> pd.DataFrame:
    """Read and stack per-chromosome BLISS outputs for one model."""
    frames = []
    for f in sorted(model_dir.glob(f"{prefix}_PWAS_chr*.txt*")):
        try:
            df = pd.read_csv(f, sep="\t", low_memory=False)
        except Exception:
            continue
        if "protein" in df.columns:
            cols = ["protein", "beta", "se", "p"] + (["filename"] if "filename" in df.columns else [])
            frames.append(df[cols])
    if not frames:
        return pd.DataFrame(columns=["protein", "beta", "se", "p"])
    out = pd.concat(frames, ignore_index=True)
    out["protein"] = out["protein"].astype(str)
    out["protein"] = out.apply(canonical_key, axis=1)
    for c in ["beta", "se", "p"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["beta", "se"])
    # a canonical key may appear multiple times within a model (isoforms/aptamers):
    # keep the most significant row per key
    out = out.sort_values("p").drop_duplicates("protein")
    return out


def canonical_key(row: pd.Series) -> str:
    """Cross-model protein canonicalization matching the V14 pipeline.

    deCODE identifiers look like Proteomics_SMP_PC0_<id>_<n>_<GENE>_<alias>;
    the gene symbol is the 6th underscore-separated field.  Other models use
    plain gene symbols.  Keys are uppercased.
    """
    name = row["protein"]
    parts = name.split("_")
    if len(parts) >= 6 and parts[0].lower() == "proteomics":
        return parts[5].upper().strip()
    if parts[0].lower() == "proteomics" and "filename" in row and isinstance(row["filename"], str):
        fparts = row["filename"].replace(".RData", "").split("_")
        if len(fparts) >= 6 and fparts[0].lower() == "proteomics":
            return fparts[5].upper().strip()
    return name.upper().strip()


def meta_one(betas: np.ndarray, ses: np.ndarray):
    """Fixed-effect IVW and DerSimonian-Laird random effects."""
    k = len(betas)
    w = 1.0 / ses**2
    beta_fe = float(np.sum(w * betas) / np.sum(w))
    se_fe = float(np.sqrt(1.0 / np.sum(w)))
    p_fe = float(2 * stats.norm.sf(abs(beta_fe / se_fe)))
    q = float(np.sum(w * (betas - beta_fe) ** 2))
    df = k - 1
    c = np.sum(w) - np.sum(w**2) / np.sum(w)
    tau2 = max(0.0, (q - df) / c) if c > 0 else 0.0
    i2 = max(0.0, (q - df) / q) * 100 if q > 0 else 0.0
    wr = 1.0 / (ses**2 + tau2)
    beta_re = float(np.sum(wr * betas) / np.sum(wr))
    se_re = float(np.sqrt(1.0 / np.sum(wr)))
    p_re = float(2 * stats.norm.sf(abs(beta_re / se_re)))
    return beta_fe, se_fe, p_fe, q, i2, tau2, beta_re, se_re, p_re


def analyze_endpoint(prefix: str) -> dict:
    ep_dir = BASE / prefix
    per_model = {}
    for m in MODELS:
        t = read_model_table(ep_dir / m, prefix)
        if not t.empty:
            per_model[m] = t.set_index("protein")
    if not per_model:
        print(f"[{prefix}] no model tables found", file=sys.stderr)
        return {}

    proteins = sorted(set().union(*[set(t.index) for t in per_model.values()]))
    rows = []
    for prot in proteins:
        betas, ses, ps = [], [], []
        for m, t in per_model.items():
            if prot in t.index:
                r = t.loc[prot]
                if np.isfinite(r["beta"]) and np.isfinite(r["se"]) and r["se"] > 0:
                    betas.append(r["beta"])
                        # keep the model p for nominal support
                    ps.append(r["p"] if np.isfinite(r["p"]) else 2 * stats.norm.sf(abs(r["beta"] / r["se"])))
                    ses.append(r["se"])
        if len(betas) < MIN_MODELS:
            continue
        b = np.asarray(betas)
        s = np.asarray(ses)
        p = np.asarray(ps)
        beta_fe, se_fe, p_fe, q, i2, tau2, beta_re, se_re, p_re = meta_one(b, s)
        # Leave-one-model-out ACAT checks whether the combined evidence is
        # carried by a single reference model. Conventional fixed-effect LOMO
        # is retained only as a descriptive legacy diagnostic.
        lomo_p = []
        lomo_acat_p = []
        for i in range(len(b)):
            if len(b) - 1 >= 1:
                w = 1.0 / np.delete(s, i) ** 2
                bb = np.delete(b, i)
                bl = np.sum(w * bb) / np.sum(w)
                sl = np.sqrt(1.0 / np.sum(w))
                lomo_p.append(2 * stats.norm.sf(abs(bl / sl)))
                lomo_acat_p.append(acat(np.delete(p, i)))
        sig = p < NOMINAL_P
        n_sig = int(sig.sum())
        if n_sig > 0:
            pos = np.sum(b[sig] > 0)
            consistency = max(pos, n_sig - pos) / n_sig
        else:
            consistency = np.nan
        rows.append({
            "protein": prot, "k_models": len(b),
            "beta_fe": beta_fe, "se_fe": se_fe, "p_fe": p_fe,
            "beta_re": beta_re, "se_re": se_re, "p_re": p_re,
            "cochran_q": q, "i2_percent": i2, "tau2": tau2,
            "p_acat": acat(p),
            "n_sig_models": n_sig, "sign_consistency": consistency,
            "lomo_max_p": float(max(lomo_p)) if lomo_p else np.nan,
            "lomo_acat_max_p": float(max(lomo_acat_p)) if lomo_acat_p else np.nan,
        })

    res = pd.DataFrame(rows)
    if res.empty:
        print(f"[{prefix}] empty result", file=sys.stderr)
        return {}
    res["fdr_fe"] = bh(res["p_fe"])
    res["fdr_re"] = bh(res["p_re"])
    res["fdr_acat"] = bh(res["p_acat"])

    cand = res[(res["fdr_acat"] < 0.05)
               & (res["n_sig_models"] >= MIN_MODELS)
               & (res["sign_consistency"] >= MIN_CONSISTENCY)].copy()
    cand["lomo_robust"] = cand["lomo_acat_max_p"] < NOMINAL_P

    res.to_csv(ep_dir / f"{prefix}_meta_analysis.tsv", sep="\t", index=False)
    cand.to_csv(ep_dir / f"{prefix}_candidates.tsv", sep="\t", index=False)
    summary = {
        "endpoint": prefix,
        "n_proteins_tested": int(len(res)),
        "n_candidates_registered": int(len(cand)),
        # Compatibility alias for older report code; inference is ACAT-FDR,
        # not random-effects meta-analysis.
        "n_candidates_re": int(len(cand)),
        "n_candidates_lomo_robust": int(cand["lomo_robust"].sum()),
        "median_i2_percent": float(res["i2_percent"].median()),
        "inference_family": f"{len(res)} proteins within {prefix}",
        "candidate_rule": "ACAT FDR<0.05, >=2 models nominal p<0.05, sign consistency >=0.75",
        "random_effects_role": "descriptive cross-model effect and dispersion; models share endpoint GWAS",
    }
    with (ep_dir / f"{prefix}_meta_summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    for prefix in sys.argv[1:]:
        analyze_endpoint(prefix)

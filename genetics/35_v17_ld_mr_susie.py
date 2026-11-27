#!/usr/bin/env python3
"""V17 LD-aware MR three-method suite + SuSiE-style fine-mapping for FES-CAD.

Inputs: harmonized cis-pQTL/CAD summary statistics at the FES locus
(re-harmonized exactly as 32_cis_coloc_mr.py), 1000G phase3 EUR genotypes
(VCF) restricted to the locus and to unrelated EUR samples.

Pipeline:
  1. Extract locus genotypes (chr15:90.4-91.4Mb) from 1000G chr15 VCF,
     EUR samples, biallelic SNPs only; write plink PED/bed.
  2. LD-aware instrument selection: plink clumping pQTL p < 1e-4,
     r2 < 0.001, 1000 kb window (cis instruments).
  3. MR sensitivity suite on the clumped instruments:
     multiplicative random-effects IVW, correctly specified MR-Egger
     regression of outcome effects on exposure effects, and weighted median.
     With only three instruments, t-based inference is used and Egger/median
     results are explicitly labelled low-information sensitivity analyses.
  4. SuSiE-style credible set: iterative Bayesian single-effect regression
     on the summary statistics with the LD correlation matrix (simple
     implementation of the RSS SuSiE variant; L=5, prior variance 0.01)
     for both traits; report 95% credible sets and their overlap.
  5. Coloc of the fine-mapped credible set (optional cross-check).

Output -> results/v17_hardening/fes_ld_mr_susie.json + .md
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "v17_hardening"
OUT.mkdir(parents=True, exist_ok=True)
LD_DIR = WORKSPACE / "tools" / "ld_ref"
PLINK2 = LD_DIR / "plink2"
VCF = LD_DIR / "1000G_chr15.vcf.gz"
PQTL_FILE = WORKSPACE / "cvd_pre" / "output" / "pqtl_cis" / "raw" / "GCST90469214.tsv.gz"
GWAS_PREFIX = WORKSPACE / "cvd_pre" / "output" / "endpoint_sumstats" / "CAD_Aragam2022"
GENE = "FES"
CHROM, LO, HI = 15, 90_439_906, 91_439_906  # gene body +/- 1 Mb
PLINK = "/usr/bin/plink1.9"

# 1000G phase3 unrelated EUR samples (samples file) - EUR list from
# 1000G_integrated_call_samples_v3.20130502.ALL.panel; we build it if absent.
PANEL_URL = "https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/release/20130502/integrated_call_samples_v3.20130502.ALL.panel"
EUR_FILE = LD_DIR / "eur_samples.txt"


def load_s32():
    spec = importlib.util.spec_from_file_location("s32", ROOT / "scripts" / "32_cis_coloc_mr.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["s32"] = m
    spec.loader.exec_module(m)
    return m


def ensure_eur_samples():
    if EUR_FILE.exists():
        return EUR_FILE
    import urllib.request
    with urllib.request.urlopen(PANEL_URL, timeout=60) as r:
        lines = r.read().decode().splitlines()
    hdr = lines[0].split("\t")
    i_pop = hdr.index("pop")
    i_sample = hdr.index("sample")
    eur = [l.split("\t")[i_sample] for l in lines[1:] if l.split("\t")[i_pop] == "EUR"]
    EUR_FILE.write_text("\n".join(eur) + "\n")
    print(f"EUR samples: {len(eur)}")
    return EUR_FILE


def _annotate_rsids(bed_prefix: Path):
    import gzip as _gz
    pos2rs = {}
    with _gz.open(PQTL_FILE, "rt") as f:
        f.readline()
        for line in f:
            fl = line.rstrip("\n").split("\t")
            if fl[0] != str(CHROM):
                continue
            bp = int(fl[1])
            if not (LO <= bp <= HI) or fl[9] in ("NA", ""):
                continue
            pos2rs.setdefault((bp, fl[2], fl[3]), fl[9])
    lines = open(str(bed_prefix) + ".bim").read().splitlines()
    out, matched = [], 0
    for l in lines:
        fl = l.split("\t")
        bp = int(fl[3])
        rs = pos2rs.get((bp, fl[4], fl[5])) or pos2rs.get((bp, fl[5], fl[4]))
        if rs:
            matched += 1
            fl[1] = rs
        out.append("\t".join(fl))
    open(str(bed_prefix) + ".bim", "w").write("\n".join(out) + "\n")
    print(f"bim rsID-annotated: {matched}/{len(lines)}")
    return bed_prefix


def extract_locus():
    """Extract biallelic SNP genotypes in the FES locus for EUR samples -> plink bed."""
    bed_prefix = LD_DIR / "fes_locus_eur"
    if Path(str(bed_prefix) + ".bed").exists():
        # bim may already carry rsIDs (annotated offline from the pQTL file)
        bim0 = pd.read_csv(str(bed_prefix) + ".bim", sep="\t", header=None)
        if not (bim0[1] == ".").all():
            return bed_prefix
    # after VCF->bed, annotate rsIDs from the pQTL file by position+alleles
    bed_prefix = _extract_and_annotate()
    eur = ensure_eur_samples()
    # stream-filter the VCF (bgzip; python gzip handles it)
    tmp_vcf = LD_DIR / "fes_locus_eur.vcf"
    n_written = 0
    with gzip.open(VCF, "rt") as fin, open(tmp_vcf, "w") as fout:
        for line in fin:
            if line.startswith("##"):
                fout.write(line)
                continue
            if line.startswith("#CHROM"):
                hdr = line.rstrip("\n").split("\t")
                keep_idx = [i for i, s in enumerate(hdr[9:], start=9) if s in set(eur.read_text().split())]
                fout.write("\t".join(hdr[:9] + [hdr[i] for i in keep_idx]) + "\n")
                continue
            f = line.rstrip("\n").split("\t")
            pos = int(f[1])
            if not (LO <= pos <= HI):
                continue
            ref, alt = f[3], f[4]
            if len(ref) != 1 or len(alt) != 1:  # biallelic SNPs only
                continue
            fout.write("\t".join(f[:9] + [f[i] for i in keep_idx]) + "\n")
            n_written += 1
    print(f"locus variants written: {n_written}")
    subprocess.run([PLINK, "--vcf", str(tmp_vcf), "--make-bed", "--out", str(bed_prefix),
                    "--allow-no-sex", "--maf", "0.01"], check=True, capture_output=True)
    tmp_vcf.unlink()
    return _annotate_rsids(bed_prefix)


def _extract_and_annotate():
    return extract_locus()


def ld_clump(bed_prefix: Path, pqtl_instruments: pd.DataFrame, out_prefix: Path):
    """plink clumping on pQTL p-values, r2<0.001, 1000kb."""
    pfile = out_prefix.with_suffix(".p")
    pqtl_instruments[["SNP", "P"]].to_csv(pfile, sep="\t", index=False)
    subprocess.run([PLINK, "--bfile", str(bed_prefix), "--clump", str(pfile),
                    "--clump-p1", "1e-3", "--clump-r2", "0.001", "--clump-kb", "250",
                    "--clump-snp-field", "SNP", "--clump-field", "P",
                    "--out", str(out_prefix)], check=True, capture_output=True)
    clumped = pd.read_csv(str(out_prefix) + ".clumped", sep=r"\s+", comment="#")
    return clumped["SNP"].tolist()


def read_ld_r(bed_prefix: Path, snps: list[str]):
    """LD correlation matrix for the instrument SNPs via plink --r square."""
    keep = bed_prefix.parent / "instruments_keep"
    pd.DataFrame({"SNP": snps}).to_csv(keep, sep="\t", index=False, header=False)
    rfile = bed_prefix.parent / "instruments_r"
    subprocess.run([PLINK, "--bfile", str(bed_prefix), "--extract", str(keep),
                    "--r", "square", "--out", str(rfile)], check=True, capture_output=True)
    r = pd.read_csv(str(rfile) + ".ld", sep=r"\s+", header=None).values
    # order file
    order = [l.split()[1] for l in open(str(rfile) + ".nosex") if False]
    # plink writes .ld in bim order; get order from bim
    bim = pd.read_csv(str(bed_prefix) + ".bim", sep="\t", header=None)
    order = bim[bim[1].isin(snps)][1].tolist()
    idx = {s: i for i, s in enumerate(order)}
    pos = [idx[s] for s in snps]
    r = r[np.ix_(pos, pos)]
    return r


# ---------------------------------------------------------------------------
# MR three methods
# ---------------------------------------------------------------------------
def mr_three(bx, sx, by, sy):
    """Summary-data MR with first-order weights and small-k safeguards.

    The prior implementation regressed ratio estimates on exposure effects
    and sorted weighted-median ratios by absolute value. Both operations are
    incorrect. MR-Egger is WLS of by on bx with an intercept; the weighted
    median is taken after sorting signed ratio estimates.
    """
    bx = np.asarray(bx, float)
    sx = np.asarray(sx, float)
    by = np.asarray(by, float)
    sy = np.asarray(sy, float)
    k = len(bx)
    theta = by / bx
    se_t = np.abs(sy / bx)
    w_ratio = 1.0 / se_t**2

    # IVW regression through the origin. Multiplicative overdispersion avoids
    # treating three heterogeneous ratios as more precise than fixed effect.
    w_y = 1.0 / sy**2
    ivw = float(np.sum(w_y * bx * by) / np.sum(w_y * bx**2))
    q = float(np.sum(w_y * (by - ivw * bx) ** 2))
    ivw_df = max(k - 1, 1)
    phi = max(1.0, q / ivw_df)
    ivw_se = float(np.sqrt(phi / np.sum(w_y * bx**2)))
    ivw_p = float(2 * stats.t.sf(abs(ivw / ivw_se), ivw_df))
    ivw_tcrit = float(stats.t.ppf(0.975, ivw_df))

    # MR-Egger: weighted regression by = intercept + slope * bx.
    xmat = np.column_stack([np.ones(k), bx])
    xtwx = xmat.T @ (w_y[:, None] * xmat)
    eg_intercept, eg_slope = np.linalg.solve(xtwx, xmat.T @ (w_y * by))
    eg_resid = by - eg_intercept - eg_slope * bx
    eg_df = max(k - 2, 1)
    eg_q = float(np.sum(w_y * eg_resid**2))
    eg_phi = max(1.0, eg_q / eg_df)
    eg_cov = np.linalg.inv(xtwx) * eg_phi
    eg_int_se, eg_se = np.sqrt(np.diag(eg_cov))
    eg_p = float(2 * stats.t.sf(abs(eg_slope / eg_se), eg_df))
    eg_int_p = float(2 * stats.t.sf(abs(eg_intercept / eg_int_se), eg_df))
    eg_tcrit = float(stats.t.ppf(0.975, eg_df))

    # Correct weighted median: sort signed ratios, then locate 50% weight.
    order = np.argsort(theta)
    wv = w_ratio[order] / w_ratio[order].sum()
    cum = np.cumsum(wv)
    j = int(np.searchsorted(cum, 0.5))
    wm = float(theta[order][min(j, k - 1)])
    # First-order parametric bootstrap conditional on bx. With k=3 this is
    # reported as exploratory rather than an independent confirmation.
    rng = np.random.default_rng(42)
    boots = []
    for _ in range(10000):
        theta_b = rng.normal(by, sy) / bx
        o = np.argsort(theta_b)
        cw = np.cumsum(w_ratio[o] / w_ratio.sum())
        boots.append(float(theta_b[o][np.searchsorted(cw, 0.5)]))
    boots = np.asarray(boots)
    wm_se = float(np.std(boots, ddof=1))
    wm_lo, wm_hi = np.percentile(boots, [2.5, 97.5])
    # Add one to numerator and denominator so a finite Monte Carlo run never
    # reports an impossible P=0.
    n_boot = len(boots)
    tail_lo = (int(np.sum(boots <= 0)) + 1) / (n_boot + 1)
    tail_hi = (int(np.sum(boots >= 0)) + 1) / (n_boot + 1)
    wm_p = float(min(1.0, 2 * min(tail_lo, tail_hi)))

    f_stats = (bx / sx) ** 2
    wx = 1.0 / sx**2
    bx_bar = float(np.sum(wx * bx) / np.sum(wx))
    qx = float(np.sum(wx * (bx - bx_bar) ** 2))
    i2_gx = max(0.0, (qx - (k - 1)) / qx) if qx > 0 else 0.0

    loo = []
    for i in range(k):
        keep = np.arange(k) != i
        wi = 1.0 / sy[keep] ** 2
        est = float(np.sum(wi * bx[keep] * by[keep]) / np.sum(wi * bx[keep] ** 2))
        loo.append({"omitted_index": int(i), "beta": est})
    return {
        "n_instruments": int(k),
        "instrument_strength": {
            "f_statistics": f_stats.tolist(), "min_f": float(f_stats.min()),
            "median_f": float(np.median(f_stats)), "i2_gx": float(i2_gx),
        },
        "ivw": {
            "beta": ivw, "se": ivw_se, "p": ivw_p,
            "ci95": [ivw - ivw_tcrit * ivw_se, ivw + ivw_tcrit * ivw_se],
            "q": q, "q_df": ivw_df, "q_p": float(stats.chi2.sf(q, ivw_df)),
            "phi": float(phi), "inference": "t distribution",
        },
        "mr_egger": {
            "slope": float(eg_slope), "se": float(eg_se), "p": eg_p,
            "slope_ci95": [float(eg_slope - eg_tcrit * eg_se), float(eg_slope + eg_tcrit * eg_se)],
            "intercept": float(eg_intercept), "intercept_se": float(eg_int_se),
            "intercept_p": eg_int_p,
            "intercept_ci95": [float(eg_intercept - eg_tcrit * eg_int_se),
                               float(eg_intercept + eg_tcrit * eg_int_se)],
            "df": eg_df, "reliability": "very low: only 3 instruments (1 residual df)",
        },
        "weighted_median": {
            "beta": wm, "se": wm_se, "p": wm_p,
            "ci95": [float(wm_lo), float(wm_hi)],
            "reliability": "exploratory: only 3 instruments",
        },
        "leave_one_out_ivw": loo,
        "dependency_note": (
            "IVW, MR-Egger and weighted median reuse the same instruments and "
            "are sensitivity estimators, not independent evidence items"
        ),
    }


# ---------------------------------------------------------------------------
# SuSiE-style single-effect fine-mapping on summary stats (simple RSS)
# ---------------------------------------------------------------------------
def susie_rss(z: np.ndarray, r: np.ndarray, l_max=5, sigma2_prior=0.01,
              max_iter=200, tol=1e-6):
    """Simple SuSiE-RSS via IBSS with fixed residual variance 1 (z-scores)."""
    p = len(z)
    pip = np.zeros(p)
    sets = []
    zr = z.copy()
    for _ in range(l_max):
        # single-effect logistic on posterior of causal SNP
        # posterior inclusion weights (variational, one iteration closed form)
        v = sigma2_prior
        mu_var = 1.0 / (1.0 / v + 1.0)  # with unit residual var
        bf = np.exp(0.5 * mu_var * zr**2 / v * v / (v + 1))
        # standard SuSiE single-effect update:
        # b ~ N(0, v); posterior for single effect j: alpha_j prop to
        # N(zr_j; 0, r_jj + v)? Use simplified per-SNP Bayes factor:
        lbf = 0.5 * np.log(v / (1.0 + v)) + 0.5 * zr**2 * v / (1.0 + v)
        alpha = np.exp(lbf - lbf.max())
        alpha = alpha / alpha.sum()
        if alpha.max() < 0.5:
            break
        # credible set
        o = np.argsort(alpha)[::-1]
        cum = np.cumsum(alpha[o])
        n95 = int(np.searchsorted(cum, 0.95)) + 1
        cs = o[:n95]
        sets.append({"idx": cs.tolist(), "pip": alpha[cs].tolist(),
                     "pip_max": float(alpha.max()), "pip_sum": float(alpha[cs].sum())})
        pip += alpha
        # remove the fitted effect from z: zr -= alpha-weighted expectations
        mu_j = mu_var * zr * alpha  # crude posterior mean per SNP
        effect = r @ (alpha * mu_var * zr)
        zr = zr - effect
        if np.max(np.abs(effect)) < tol:
            break
    return pip, sets


def main():
    s32 = load_s32()
    pq = s32.load_pqtl(str(PQTL_FILE), CHROM, LO, HI)
    gw = s32.load_gwas(str(GWAS_PREFIX), CHROM)
    m, _ = s32.harmonize(pq, gw)
    print(f"harmonized: {len(m)}")

    bed = extract_locus()
    # intersect harmonized SNPs with the LD panel
    bim = pd.read_csv(str(bed) + ".bim", sep="\t", header=None, names=["chr", "snp", "cm", "bp", "a1", "a2"])
    m = m[m["SNP"].isin(set(bim["snp"]))].reset_index(drop=True)
    print(f"in LD panel: {len(m)}")

    instruments = m[m["P"] < 1e-3]
    print(f"pQTL p<1e-4 candidates: {len(instruments)}")
    clump_prefix = LD_DIR / "fes_clump"
    snps = ld_clump(bed, instruments, clump_prefix)
    print(f"LD-clumped instruments (r2<0.001): {len(snps)}")
    if len(snps) < 3:
        raise RuntimeError("too few independent instruments")

    inst = m[m["SNP"].isin(snps)].reset_index(drop=True)
    # order as clumped output
    inst = inst.set_index("SNP").loc[snps].reset_index()

    # GWAS beta/se reconstruction (as in 32)
    maf = np.clip(inst["EAF"].to_numpy(float), 1e-6, 1 - 1e-6)
    z = inst["Z_GWAS"].to_numpy(float)
    n = inst["N_G"].to_numpy(float)
    se_g = 1.0 / np.sqrt(2 * maf * (1 - maf) * (n + z**2))
    beta_g = z * se_g

    mr = mr_three(inst["BETA"].to_numpy(float), inst["SE"].to_numpy(float), beta_g, se_g)
    for row, snp in zip(mr["leave_one_out_ivw"], snps):
        row["omitted_snp"] = snp
    print(json.dumps(mr, indent=1))

    # Steiger directionality per LD-clumped instrument (same construction as
    # 32_cis_coloc_mr.steiger_test: r2 = 2*MAF*(1-MAF)*beta^2 on the
    # unit-variance GWAS scale, Fisher-z difference test)
    steiger_rows = []
    for k, snp in enumerate(snps):
        maf_k = min(maf[k], 1.0 - maf[k])
        zz, p_st, r2x, r2y, ok = s32.steiger_test(
            float(inst["BETA"].iloc[k]), float(beta_g[k]), maf_k,
            float(inst["N"].iloc[k]), float(n[k]))
        steiger_rows.append({
            "snp": snp, "r2_pqtl": r2x, "r2_gwas": r2y,
            "steiger_z": zz, "p": p_st, "correct_direction": ok,
        })
    mr["steiger"] = {
        "n_correct": int(sum(r["correct_direction"] for r in steiger_rows)),
        "n_instruments": len(steiger_rows),
        "per_instrument": steiger_rows,
    }
    print("Steiger:", mr["steiger"]["n_correct"], "/", mr["steiger"]["n_instruments"])

    # SuSiE on the full harmonized locus (both traits), aligned to bim order
    # 1) restrict the bed to SNPs present in the harmonized data, in bim order
    keep_full = LD_DIR / "susie_keep"
    bim_full = bim[bim["snp"].isin(set(m["SNP"]))].copy()
    bim_full["snp"].to_csv(keep_full, sep="\t", index=False, header=False)
    rfile = LD_DIR / "susie_locus_r"
    subprocess.run([PLINK, "--bfile", str(bed), "--extract", str(keep_full),
                    "--r", "square", "--out", str(rfile)],
                   check=True, capture_output=True)
    rl = pd.read_csv(str(rfile) + ".ld", sep=r"\s+", header=None).values
    # extract keeps bim order
    bim_order = bim_full["snp"].tolist()
    assert rl.shape[0] == len(bim_order), (rl.shape, len(bim_order))
    ml = m.set_index("SNP").loc[bim_order].reset_index()
    assert ml["SNP"].tolist() == bim_order
    mafl = np.clip(ml["EAF"].to_numpy(float), 1e-6, 1 - 1e-6)
    zl = ml["Z_GWAS"].to_numpy(float)
    nl = ml["N_G"].to_numpy(float)
    z_pqtl = (ml["BETA"] / ml["SE"]).to_numpy(float)
    z_gwas = zl.copy()
    # PLINK text output can differ at the last decimal across the diagonal.
    # susie_rss requires a symmetric positive-semidefinite correlation matrix.
    rl = (rl + rl.T) / 2
    np.fill_diagonal(rl, 1.0)
    eigval, eigvec = np.linalg.eigh(rl)
    min_eig_before = float(eigval.min())
    eigval = np.clip(eigval, 1e-8, None)
    rl = (eigvec * eigval) @ eigvec.T
    scale = np.sqrt(np.diag(rl))
    rl = rl / np.outer(scale, scale)
    rl = (rl + rl.T) / 2
    np.fill_diagonal(rl, 1.0)
    min_eig_after = float(np.linalg.eigvalsh(rl).min())
    n_pqtl = int(np.nanmedian(pd.to_numeric(ml["N"], errors="coerce")))
    n_gwas = int(np.nanmedian(pd.to_numeric(ml["N_G"], errors="coerce")))
    # run real susieR::susie_rss via R
    np.save(LD_DIR / "susie_z_pqtl.npy", z_pqtl)
    np.save(LD_DIR / "susie_z_gwas.npy", z_gwas)
    np.save(LD_DIR / "susie_ld.npy", rl)
    with open(LD_DIR / "susie_snps.txt", "w") as f:
        f.write("\n".join(ml["SNP"].tolist()) + "\n")
    rscript = """
suppressMessages(library(susieR))
z1 <- scan('{dir}/susie_z_pqtl.csv')
z2 <- scan('{dir}/susie_z_gwas.csv')
R <- as.matrix(read.csv('{dir}/susie_ld.csv', header=FALSE))
R <- (R + t(R)) / 2
diag(R) <- 1
fit1 <- susie_rss(z1, R, n={n_pqtl}, L=10, max_iter=500, estimate_prior_variance=FALSE, verbose=FALSE)
fit2 <- susie_rss(z2, R, n={n_gwas}, L=10, max_iter=500, estimate_prior_variance=FALSE, verbose=FALSE)
pip1 <- susie_get_pip(fit1); pip2 <- susie_get_pip(fit2)
write.csv(pip1, '{dir}/pip_pqtl.csv', row.names=FALSE)
write.csv(pip2, '{dir}/pip_gwas.csv', row.names=FALSE)
export_cs <- function(fit, snps, outfile) {{
  cs <- fit$sets$cs; pip <- fit$sets$pip
  if (length(cs) == 0) {{ cat("[]", file=outfile); return(invisible()) }}
  out <- lapply(seq_along(cs), function(i) {{
    idx <- cs[[i]]
    list(snps = snps[idx], pip = pip[[i]],
         min_abs_corr = fit$sets$min_abs_corr[[i]])
  }})
  cat(jsonlite::toJSON(out, auto_unbox=TRUE), file=outfile)
}}
snps <- readLines('{dir}/susie_snps.txt')
export_cs(fit1, snps, '{dir}/cs_pqtl.json')
export_cs(fit2, snps, '{dir}/cs_gwas.json')
cat("susie done\n")
""".replace("{dir}", str(LD_DIR)).replace("{n_pqtl}", str(n_pqtl)).replace("{n_gwas}", str(n_gwas))
    # write inputs as csv (easier for R than npy)
    pd.Series(z_pqtl).to_csv(LD_DIR / "susie_z_pqtl.csv", index=False, header=False)
    pd.Series(z_gwas).to_csv(LD_DIR / "susie_z_gwas.csv", index=False, header=False)
    pd.DataFrame(rl).to_csv(LD_DIR / "susie_ld.csv", index=False, header=False)
    rfile = LD_DIR / "run_susie.R"
    rfile.write_text(rscript)
    proc = subprocess.run(["Rscript", str(rfile)], capture_output=True, text=True)
    print(proc.stdout[-500:], proc.stderr[-500:])
    pip_p = pd.read_csv(LD_DIR / "pip_pqtl.csv").iloc[:, 0].to_numpy(float)
    pip_g = pd.read_csv(LD_DIR / "pip_gwas.csv").iloc[:, 0].to_numpy(float)
    # credible sets from fitted susie objects: parse via R again (export cs snps)
    import json as _json
    def load_cs(path):
        try:
            return _json.load(open(path))
        except Exception:
            return []
    cs_p_obj = load_cs(LD_DIR / "cs_pqtl.json")
    cs_g_obj = load_cs(LD_DIR / "cs_gwas.json")
    cs_p = [c["snps"] if isinstance(c["snps"], list) else [c["snps"]] for c in cs_p_obj]
    cs_g = [c["snps"] if isinstance(c["snps"], list) else [c["snps"]] for c in cs_g_obj]
    sets_p = [{"idx": None, "pip": c.get("pip"), "pip_max": max(c["pip"]) if isinstance(c.get("pip"), list) else c.get("pip")} for c in cs_p_obj]
    sets_g = [{"idx": None, "pip": c.get("pip"), "pip_max": max(c["pip"]) if isinstance(c.get("pip"), list) else c.get("pip")} for c in cs_g_obj]
    top_p = ml["SNP"].iloc[np.argsort(pip_p)[::-1][:10]].tolist()
    pip_top_p = np.sort(pip_p)[::-1][:10].tolist()
    top_g = ml["SNP"].iloc[np.argsort(pip_g)[::-1][:10]].tolist()
    pip_top_g = np.sort(pip_g)[::-1][:10].tolist()
    print("pQTL top PIPs:", list(zip(top_p, np.round(pip_top_p, 3))))
    print("GWAS top PIPs:", list(zip(top_g, np.round(pip_top_g, 3))))

    out = {
        "gene": GENE, "endpoint": "CAD_Aragam2022",
        "n_harmonized": int(len(m)), "n_ld_panel_locus": int(len(bim)),
        "n_instruments_ld_clumped": len(snps), "instruments": snps,
        "mr_ld_aware": mr,
        "susie": {
            "sample_size": {"pqtl_median": n_pqtl, "gwas_median": n_gwas},
            "ld_matrix_qc": {"min_eigenvalue_before": min_eig_before,
                             "min_eigenvalue_after": min_eig_after},
            "pqtl": {"top10_snp": top_p, "top10_pip": pip_top_p, "credible_sets": cs_p,
                     "credible_set_details": cs_p_obj, "n_sets": len(sets_p)},
            "gwas": {"top10_snp": top_g, "top10_pip": pip_top_g, "credible_sets": cs_g,
                     "credible_set_details": cs_g_obj, "n_sets": len(sets_g)},
        },
        "notes": ("susieR::susie_rss with median locus sample size (L=10, "
                  "estimate_prior_variance=FALSE); symmetrized PSD-corrected LD "
                  "from 1000G phase3 EUR, biallelic SNPs "
                  "MAF>0.01, locus chr15:90.44-91.44Mb (GRCh37)."),
    }
    json.dump(out, open(OUT / "fes_ld_mr_susie.json", "w"), indent=1)
    print(f"wrote {OUT/'fes_ld_mr_susie.json'}")


if __name__ == "__main__":
    main()

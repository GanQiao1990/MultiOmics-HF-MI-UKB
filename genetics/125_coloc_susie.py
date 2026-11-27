"""coloc.susie for the 14 grid/permutation passers + FES/LPA (both endpoints).

Per test: harmonized cis table -> PLINK dosage extraction for the variant set
(1000G EUR Phase3 plink reference, GRCh37) -> R runsusie on pQTL and GWAS
summary statistics with the same 1000G EUR LD matrix -> coloc.susie.

Outputs (results/v18_global_fdr/coloc_susie/):
    <gene>_<endpoint>_susie_pairs.tsv   credible-set pair posterior table
    susie_summary.tsv                   per-test status / max PP.H4 / n sets
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CIS = ROOT / "results/v8_revision_2026-09-29/cis_tables"
FAM = ROOT / "manuscript/supplementary/TableS6d_native_coloc_family.tsv"
LD_DIR = Path("/home/qiao/biobank/tools/ldsc_ref/sldsc_ref/1000G_EUR_Phase3_plink")
OUT = ROOT / "results/v18_global_fdr/coloc_susie"
PLINK = "plink1.9"

TARGETS = []  # (gene, endpoint, chr)


def build_targets():
    fam = pd.read_csv(FAM, sep="\t")
    sel = fam[ fam.grid_and_perm_pass | fam.gene.isin(["LPA", "FES"]) ]
    for r in sel.itertuples():
        TARGETS.append((r.gene, r.endpoint, int(r.chr)))
    return TARGETS


R_RUNNER = r"""
args <- commandArgs(trailingOnly=TRUE)
harm_file <- args[1]; raw_file <- args[2]; out_pairs <- args[3]; out_stat <- args[4]
suppressPackageStartupMessages({library(coloc); library(susieR)})
res <- tryCatch({
  d <- read.delim(harm_file, stringsAsFactors=FALSE)
  raw <- read.table(raw_file, header=TRUE, stringsAsFactors=FALSE, check.names=FALSE)
  # plink --recode A names dosage columns <snp>_<counted_allele>
  dose <- raw[, -(1:6), drop=FALSE]
  counted <- sub("^.*_", "", names(dose))
  names(dose) <- sub("_.*$", "", names(dose))
  keep <- d$SNP %in% names(dose)
  d <- d[keep, , drop=FALSE]
  X <- as.matrix(dose[, d$SNP, drop=FALSE])
  storage.mode(X) <- "double"
  for (j in seq_len(ncol(X))) { v <- X[, j]; v[is.na(v)] <- mean(v, na.rm=TRUE); X[, j] <- v }
  # align LD allele coding to the harmonized effect allele (EA); BETA_GWAS is
  # already multiplied by sign_flip into EA coding upstream
  s <- ifelse(counted[match(d$SNP, names(dose))] == d$EA, 1, -1)
  R_mat <- cor(X); R_mat <- diag(s) %*% R_mat %*% diag(s)
  dimnames(R_mat) <- list(d$SNP, d$SNP)
  R_mat[is.na(R_mat)] <- 0; diag(R_mat) <- 1
  keep2 <- is.finite(d$BETA) & is.finite(d$SE) & d$SE>0 & is.finite(d$BETA_GWAS) & is.finite(d$SE_GWAS) & d$SE_GWAS>0
  d <- d[keep2, , drop=FALSE]; R_mat <- R_mat[d$SNP, d$SNP]
  kp <- is.finite(d$EAF) & d$EAF>0 & d$EAF<1 & is.finite(d$N)
  sdY <- coloc:::sdY.est(d$SE[kp]^2, pmin(d$EAF[kp],1-d$EAF[kp]), median(d$N[kp]))
  pqtl <- list(beta=d$BETA, varbeta=d$SE^2, snp=d$SNP, type="quant",
               sdY=sdY, N=median(d$N, na.rm=TRUE), LD=R_mat)
  gwas <- list(beta=d$BETA_GWAS, varbeta=d$SE_GWAS^2, snp=d$SNP, type="cc",
               N=median(d$N_G, na.rm=TRUE), LD=R_mat)
  S1 <- coloc::runsusie(pqtl, repeat_until_convergence=FALSE,
                        estimate_residual_variance=TRUE, max_iter=300)
  S2 <- coloc::runsusie(gwas, repeat_until_convergence=FALSE,
                        estimate_residual_variance=TRUE, max_iter=300)
  ncs1 <- ifelse(is.null(S1$sets$cs), 0, length(S1$sets$cs))
  ncs2 <- ifelse(is.null(S2$sets$cs), 0, length(S2$sets$cs))
  conv <- paste0(isTRUE(S1$converged), "|", isTRUE(S2$converged))
  if (ncs1 == 0 || ncs2 == 0) {
    data.frame(status=paste0("no_credible_sets pqtl=",ncs1," gwas=",ncs2),
               converged=conv, n_vars=nrow(d), n_cs_pqtl=ncs1, n_cs_gwas=ncs2,
               n_pairs=0, n_pairs_H4ge0.8=0, max_PP_H4=NA_real_,
               n_flipped=sum(s<0)) -> out
    write.table(out, out_stat, sep="\t", row.names=FALSE, quote=FALSE)
    quit(save="no", status=0)
  }
  ans <- coloc::coloc.susie(S1, S2, p1=1e-4, p2=1e-4, p12=1e-6)
  tab <- as.data.frame(ans$summary)
  write.table(tab, out_pairs, sep="\t", row.names=FALSE, quote=FALSE)
  maxh4 <- if (nrow(tab)) max(tab$PP.H4.abf, na.rm=TRUE) else NA_real_
  nh4 <- if (nrow(tab)) sum(tab$PP.H4.abf >= 0.8, na.rm=TRUE) else 0
  data.frame(status="ok", converged=conv, n_vars=nrow(d), n_cs_pqtl=ncs1,
             n_cs_gwas=ncs2, n_pairs=nrow(tab), n_pairs_H4ge0.8=nh4,
             max_PP_H4=maxh4, n_flipped=sum(s<0))
}, error=function(e) data.frame(status=paste("error:", conditionMessage(e)),
  converged=NA, n_vars=NA, n_cs_pqtl=NA, n_cs_gwas=NA, n_pairs=NA,
  n_pairs_H4ge0.8=NA, max_PP_H4=NA, n_flipped=NA))
write.table(res, out_stat, sep="\t", row.names=FALSE, quote=FALSE)
"""


def extract_dosage(gene, endpoint, chrom, snps, workdir):
    """PLINK dosage extraction for the variant set; returns raw file path."""
    snpfile = workdir / f"{gene}_{endpoint}.snps"
    snpfile.write_text("\n".join(sorted(snps)) + "\n")
    bed = LD_DIR / f"1000G.EUR.QC.{chrom}"
    raw = workdir / f"{gene}_{endpoint}"
    cmd = [PLINK, "--bfile", str(bed), "--extract", str(snpfile),
           "--recode", "A", "--out", str(raw)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 or not (workdir / f"{gene}_{endpoint}.raw").exists():
        raise RuntimeError(f"plink failed for {gene}_{endpoint}: {r.stderr[-400:]}")
    return workdir / f"{gene}_{endpoint}.raw"


def run_one(gene, endpoint, chrom):
    harm = CIS / f"{gene}_{endpoint}_harmonized.tsv"
    if not harm.exists():
        return {"gene": gene, "endpoint": endpoint, "status": "missing harmonized"}
    d = pd.read_csv(harm, sep="\t", usecols=["SNP"])
    raw = extract_dosage(gene, endpoint, chrom, set(d.SNP), OUT)
    rscript = OUT / f"{gene}_{endpoint}.R"
    rscript.write_text(R_RUNNER)
    pairs = OUT / f"{gene}_{endpoint}_susie_pairs.tsv"
    stat = OUT / f"{gene}_{endpoint}_susie_stat.tsv"
    r = subprocess.run(["Rscript", str(rscript), str(harm), str(raw),
                        str(pairs), str(stat)],
                       capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        return {"gene": gene, "endpoint": endpoint,
                "status": f"R fail: {r.stderr[-300:]}"}
    s = pd.read_csv(stat, sep="\t").iloc[0].to_dict()
    s.update(gene=gene, endpoint=endpoint)
    return s


def main():
    from concurrent.futures import ProcessPoolExecutor
    OUT.mkdir(parents=True, exist_ok=True)
    targets = build_targets()
    print(f"{len(targets)} tests", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(run_one, g, e, c): (g, e)
                for g, e, c in targets}
        rows = []
        for f in futs:
            try:
                rows.append(f.result())
            except Exception as e:
                g, ep = futs[f]
                rows.append({"gene": g, "endpoint": ep,
                             "status": f"driver error: {e}"})
            print(rows[-1].get("gene"), rows[-1].get("endpoint"),
                  rows[-1].get("status"), flush=True)
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "susie_summary.tsv", sep="\t", index=False)
    print(tab.to_string())


if __name__ == "__main__":
    main()

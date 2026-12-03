#!/usr/bin/env python3
"""In-silico CRISPR knockdown verification of iMeta 2026 colocalized genes using CellGemma (k562)."""

import json
import glob
import math
import os
import random
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path("/home/qiao/biobank/UKB_RAP/integrated_reportv3")
XLSX_PATH = ROOT / "submission/iMeta_2026/UPLOAD_20261118/supplementary/Supporting_Information_Tables.xlsx"
OUT_DIR = ROOT / "results/cellgemma_addendum"
SERVICE_URL = os.environ.get("CELLGEMMA_URL", "http://127.0.0.1:8091")

SEEDS = [0, 1, 2]
CELL_INDICES = [0, 1, 2]
MIN_SUPPORT = 6  # >= 2/3 of 9 runs


def find_cellgemma_assets():
    snaps = sorted(glob.glob("/home/qiao/cellgemma/hf_cache/models--google--cellgemma-e4b/snapshots/*"))
    if not snaps:
        raise FileNotFoundError("CellGemma snapshot not found")
    snap = Path(snaps[0])
    with open(snap / "kg_sentences.json", encoding="utf-8") as f:
        kg = json.load(f)
    with open(snap / "controls_sample.json", encoding="utf-8") as f:
        controls = json.load(f)
    return kg, controls


def load_manuscript_sets():
    wb = openpyxl.load_workbook(XLSX_PATH, read_only=True, data_only=True)

    def read_df(sheet):
        ws = wb[sheet]
        rows = list(ws.iter_rows(values_only=True))
        hdr = [str(x) if x is not None else "" for x in rows[0]]
        data = [r for r in rows[1:] if any(x is not None for x in r)]
        return pd.DataFrame(data, columns=hdr)

    df_coloc = read_df("S35_coloc_MR_ledger")
    df_pwas = read_df("S28_pwas_global_fdr")
    df_olink = read_df("S31_olink_assoc_panel")

    coloc_genes = sorted(set(df_coloc["gene"].dropna().astype(str).str.upper()))
    if "LPA" not in coloc_genes:
        coloc_genes.append("LPA")

    pwas_cands = set(
        df_pwas.loc[df_pwas["candidate_endpointwise"] == True, "protein"]
        .dropna().astype(str).str.upper()
    )
    pwas_all = set(df_pwas["protein"].dropna().astype(str).str.upper())

    olink_sig = df_olink.loc[pd.to_numeric(df_olink["fdr"], errors="coerce") < 0.05].copy()
    olink_sig["gene_u"] = olink_sig["gene"].dropna().astype(str).str.upper()
    olink_sig_genes = set(olink_sig["gene_u"].dropna())
    olink_all_genes = set(df_olink["gene"].dropna().astype(str).str.upper())

    # Mean Olink beta per gene across endpoints for directional reference
    olink_beta = (
        olink_sig.groupby("gene_u")["beta"]
        .apply(lambda s: float(np.mean(pd.to_numeric(s, errors="coerce"))))
        .to_dict()
    )

    return {
        "df_coloc": df_coloc,
        "coloc_genes": coloc_genes,
        "pwas_cands": pwas_cands,
        "pwas_all": pwas_all,
        "olink_sig_genes": olink_sig_genes,
        "olink_all_genes": olink_all_genes,
        "olink_beta": olink_beta,
    }


def post_json(url: str, payload: dict, timeout: int = 300) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_gene_batch(gene: str, kg_text: str, gene_to_idx: dict[str, int]):
    reqs = []
    for cell_idx in CELL_INDICES:
        for seed in SEEDS:
            reqs.append({
                "dataset": "k562",
                "perturbation_text": f"Gene knockdown: {kg_text.strip()}",
                "cell_idx": cell_idx,
                "max_new_tokens": 1024,
                "temperature": 0.7,
                "seed": seed,
                "return_vector": True,
                "top_lfc_count": 200,
            })

    res = post_json(f"{SERVICE_URL}/predict_batch", {"requests": reqs})
    results = res["results"]

    target_idx = gene_to_idx.get(gene)
    self_lfcs = []
    up_counts = Counter()
    down_counts = Counter()
    lfc_sums = defaultdict(float)

    for r in results:
        lfc_vec = np.array(r["predicted_lfc"], dtype=np.float32)
        if target_idx is not None:
            self_lfcs.append(float(lfc_vec[target_idx]))

        if "error" in r:
            raise RuntimeError(f"predict_batch item error: {r['error']}")
        seen_up = {g.upper() for g in r.get("up_genes", []) if g.upper() in gene_to_idx}
        seen_down = {g.upper() for g in r.get("down_genes", []) if g.upper() in gene_to_idx}
        for g in seen_up:
            up_counts[g] += 1
            lfc_sums[g] += float(lfc_vec[gene_to_idx[g]])
        for g in seen_down:
            down_counts[g] += 1
            lfc_sums[g] += float(lfc_vec[gene_to_idx[g]])

    consensus = []
    n_runs = len(results)
    for g, cnt in up_counts.items():
        if cnt >= MIN_SUPPORT:
            consensus.append((g, "UP", cnt, n_runs, lfc_sums[g] / cnt))
    for g, cnt in down_counts.items():
        if cnt >= MIN_SUPPORT:
            consensus.append((g, "DOWN", cnt, n_runs, lfc_sums[g] / cnt))

    return {
        "n_runs": n_runs,
        "self_lfc_mean": float(np.mean(self_lfcs)) if self_lfcs else None,
        "self_neg_frac": float(np.mean([x < 0 for x in self_lfcs])) if self_lfcs else None,
        "consensus": consensus,
        "mean_elapsed_s": float(np.mean([r["runtime"]["total_seconds"] for r in results])),
    }


def fisher_enrich(deg_set: set[str], target_set: set[str], universe: set[str]):
    a = len(deg_set & target_set)
    b = len(deg_set - target_set)
    c = len(target_set - deg_set)
    d = len(universe - (deg_set | target_set))
    if len(deg_set) == 0 or len(target_set) == 0:
        return a, 1.0, 1.0
    odds, p = fisher_exact([[a, b], [c, d]], alternative="greater")
    return a, float(odds), float(p)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kg, controls = find_cellgemma_assets()
    ms = load_manuscript_sets()

    k562_genes = [g.upper() for g in controls["k562"]["genes"]]
    gene_to_idx = {g: i for i, g in enumerate(k562_genes)}
    k562_set = set(k562_genes)

    # Target genes covered in both kg_sentences and k562
    target_genes = [g for g in ms["coloc_genes"] if g in kg and g in k562_set]
    skipped = [g for g in ms["coloc_genes"] if g not in target_genes]

    # 5 deterministic negative-control genes
    pool = sorted(
        (k562_set & set(kg.keys()))
        - set(ms["coloc_genes"])
        - ms["pwas_cands"]
        - ms["olink_sig_genes"]
    )
    rng = random.Random(42)
    neg_controls = rng.sample(pool, 5)

    all_genes = [(g, "coloc_target") for g in target_genes] + [
        (g, "negative_control") for g in neg_controls
    ]

    pwas_univ = k562_set & ms["pwas_all"]
    pwas_cands_k562 = ms["pwas_cands"] & k562_set
    olink_univ = k562_set & ms["olink_all_genes"]
    olink_sig_k562 = ms["olink_sig_genes"] & k562_set

    summary_rows = []
    deg_rows = []

    t0 = time.time()
    for gene, role in all_genes:
        print(f"Running {role}: {gene} ...", flush=True)
        out = run_gene_batch(gene, kg[gene], gene_to_idx)
        cons_genes = {g for g, _, _, _, _ in out["consensus"]}
        n_up = sum(1 for _, d, _, _, _ in out["consensus"] if d == "UP")
        n_down = sum(1 for _, d, _, _, _ in out["consensus"] if d == "DOWN")

        pwas_ov, pwas_or, pwas_p = fisher_enrich(cons_genes & pwas_univ, pwas_cands_k562, pwas_univ)
        ol_ov, ol_or, ol_p = fisher_enrich(cons_genes & olink_univ, olink_sig_k562, olink_univ)

        summary_rows.append({
            "gene": gene,
            "role": role,
            "n_runs": out["n_runs"],
            "self_lfc_mean": out["self_lfc_mean"],
            "self_neg_frac": out["self_neg_frac"],
            "n_consensus_degs": len(out["consensus"]),
            "n_consensus_up": n_up,
            "n_consensus_down": n_down,
            "pwas_overlap": pwas_ov,
            "pwas_or": pwas_or,
            "pwas_fisher_p": pwas_p,
            "olink_fdr_overlap": ol_ov,
            "olink_or": ol_or,
            "olink_fisher_p": ol_p,
            "mean_elapsed_s": out["mean_elapsed_s"],
        })

        for dg, direction, sup, n_runs, mean_lfc in out["consensus"]:
            ol_b = ms["olink_beta"].get(dg)
            deg_rows.append({
                "perturbed_gene": gene,
                "role": role,
                "deg_gene": dg,
                "direction": direction,
                "support": sup,
                "n_runs": n_runs,
                "mean_lfc": mean_lfc,
                "in_pwas_candidates": dg in pwas_cands_k562,
                "in_olink_fdr05": dg in olink_sig_k562,
                "olink_mean_beta": ol_b,
            })

    df_sum = pd.DataFrame(summary_rows)
    df_deg = pd.DataFrame(deg_rows)
    df_sum.to_csv(OUT_DIR / "cellgemma_k562_knockdown_summary.csv", index=False)
    df_deg.to_csv(OUT_DIR / "cellgemma_k562_consensus_degs.csv", index=False)

    meta = {
        "model": "google/cellgemma-e4b",
        "dataset": "k562",
        "seeds": SEEDS,
        "cell_indices": CELL_INDICES,
        "min_support": MIN_SUPPORT,
        "target_genes": target_genes,
        "skipped_genes": skipped,
        "negative_control_genes": neg_controls,
        "pwas_universe_k562": len(pwas_univ),
        "pwas_cands_k562": len(pwas_cands_k562),
        "olink_universe_k562": len(olink_univ),
        "olink_sig_k562": len(olink_sig_k562),
        "total_wall_s": round(time.time() - t0, 2),
    }
    with open(OUT_DIR / "cellgemma_addendum_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Write markdown report
    lines = [
        "# CellGemma In-Silico CRISPR Knockdown Addendum (iMeta 2026)",
        "",
        f"- **Model**: `google/cellgemma-e4b` (`k562` native CRISPR knockdown decoder)",
        f"- **Design**: {len(target_genes)} colocalization/SuSiE target genes + {len(neg_controls)} negative-control genes; "
        f"{len(CELL_INDICES)} control cells × {len(SEEDS)} seeds = {len(CELL_INDICES)*len(SEEDS)} runs/gene; consensus threshold ≥ {MIN_SUPPORT}/{len(CELL_INDICES)*len(SEEDS)}.",
        f"- **Skipped**: {', '.join(skipped) if skipped else 'None'} (not in `k562` decoder gene vocabulary).",
        f"- **Scope**: Hypothesis-generating orthogonal *in-silico* check only; does not modify `submission/iMeta_2026/UPLOAD_20261118/`.",
        "",
        "## Per-Gene Summary",
        "",
        "| Gene | Role | Self LFC (mean) | Self < 0 frac | Consensus DEGs (Up/Down) | PWAS overlap (OR, Fisher P) | Olink FDR<0.05 overlap (OR, Fisher P) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_sum.iterrows():
        slfc = f"{r['self_lfc_mean']:.4f}" if pd.notna(r["self_lfc_mean"]) else "NA"
        sneg = f"{r['self_neg_frac']:.2f}" if pd.notna(r["self_neg_frac"]) else "NA"
        lines.append(
            f"| `{r['gene']}` | {r['role']} | {slfc} | {sneg} | "
            f"{int(r['n_consensus_degs'])} ({int(r['n_consensus_up'])}/{int(r['n_consensus_down'])}) | "
            f"{int(r['pwas_overlap'])} (OR={r['pwas_or']:.2f}, P={r['pwas_fisher_p']:.3g}) | "
            f"{int(r['olink_fdr_overlap'])} (OR={r['olink_or']:.2f}, P={r['olink_fisher_p']:.3g}) |"
        )
    with open(OUT_DIR / "cellgemma_addendum_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("DONE! Wall seconds:", meta["total_wall_s"])


if __name__ == "__main__":
    main()

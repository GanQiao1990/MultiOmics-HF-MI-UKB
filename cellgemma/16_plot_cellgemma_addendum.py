#!/usr/bin/env python3
"""Generate clean publication-quality Figure S10 for CellGemma K562 knockdown addendum."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/qiao/biobank/UKB_RAP/integrated_reportv3")
IN_CSV = ROOT / "results/cellgemma_addendum/cellgemma_k562_knockdown_summary.csv"
OUT_DIR = ROOT / "results/cellgemma_addendum"
SUPP_PDF = ROOT / "submission/iMeta_2026/UPLOAD_20261118/supplementary/FigureS10_CellGemma_Knockdown_Addendum.pdf"

def main():
    df = pd.read_csv(IN_CSV)
    targets = df[df["role"] == "coloc_target"].sort_values("olink_or", ascending=True)
    ctrls = df[df["role"] == "negative_control"].sort_values("olink_or", ascending=True)
    df_ord = pd.concat([ctrls, targets], ignore_index=True)

    y = np.arange(len(df_ord))
    genes = df_ord["gene"].tolist()
    is_target = (df_ord["role"] == "coloc_target").values

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 6.0), sharey=True, gridspec_kw={"width_ratios": [1.05, 1.0]})

    # --- Panel A: Enrichment Odds Ratios (Olink & PWAS) ---
    h = 0.34
    ax1.axvline(1.0, color="#666666", linestyle="--", linewidth=1.0, zorder=1)
    ax1.axhline(len(ctrls) - 0.5, color="#BBBBBB", linestyle=":", linewidth=1.0, zorder=1)

    olink_colors = ["#1f77b4" if t else "#9ecae1" for t in is_target]
    pwas_colors = ["#d95f02" if t else "#fdae6b" for t in is_target]

    ax1.barh(y + h/2, df_ord["olink_or"], height=h, color=olink_colors, edgecolor="none", label="Olink FDR < 0.05", zorder=3)
    ax1.barh(y - h/2, df_ord["pwas_or"], height=h, color=pwas_colors, edgecolor="none", label="PWAS candidates", zorder=3)

    for yi, row in zip(y, df_ord.itertuples()):
        if row.olink_fisher_p < 0.05:
            ax1.text(row.olink_or + 0.04, yi + h/2, f"* P={row.olink_fisher_p:.3f}",
                     va="center", ha="left", fontsize=8.5, fontweight="bold", color="#1a4e7a")

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{g} (Ctrl)" if not t else g for g, t in zip(genes, is_target)], fontsize=9)
    ax1.set_xlim(0, 2.45)
    ax1.set_xlabel("Fisher Enrichment Odds Ratio (OR)", fontsize=9.5)
    ax1.set_title("A", loc="left", fontsize=11.5, fontweight="bold", pad=6)
    ax1.legend(loc="lower right", frameon=False, fontsize=8.5)

    # --- Panel B: Consensus DEGs (Up/Down) + Self LFC ---
    ax2.axhline(len(ctrls) - 0.5, color="#BBBBBB", linestyle=":", linewidth=1.0, zorder=1)
    ax2.barh(y, df_ord["n_consensus_down"], height=0.58, color="#4c72b0", label="Downregulated (≥6/9)", zorder=3)
    ax2.barh(y, df_ord["n_consensus_up"], left=df_ord["n_consensus_down"], height=0.58, color="#dd8452", label="Upregulated (≥6/9)", zorder=3)

    for yi, row in zip(y, df_ord.itertuples()):
        tot = int(row.n_consensus_degs)
        slfc = row.self_lfc_mean
        if abs(slfc) > 0.05:
            ax2.text(tot + 6, yi, f"self LFC = {slfc:+.3f}", va="center", ha="left",
                     fontsize=8.2, fontweight="bold", color="#222222")

    ax2.set_xlim(0, 420)
    ax2.set_xlabel("Consensus DEGs in K562 (support ≥ 6/9 runs)", fontsize=9.5)
    ax2.set_title("B", loc="left", fontsize=11.5, fontweight="bold", pad=6)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.5)

    fig.tight_layout()

    pdf_out = OUT_DIR / "FigureS10_CellGemma_Knockdown_Addendum.pdf"
    png_out = OUT_DIR / "FigureS10_CellGemma_Knockdown_Addendum.png"
    fig.savefig(pdf_out, dpi=300)
    fig.savefig(png_out, dpi=300)
    fig.savefig(SUPP_PDF, dpi=300)
    print("Regenerated:", pdf_out)

if __name__ == "__main__":
    main()

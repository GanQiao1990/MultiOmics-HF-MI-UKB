"""Per-analyte NMR association screen — mirrors the Olink plasma screen design.

Design (identical to the protein association screen documented in the v12
manuscript Methods): each NMR analyte vs each recorded endpoint
(Any HF = ICD-10 I50, Any MI = I21-I22 in hospital-inpatient diagnoses
p41270) by age/sex/BMI-adjusted logistic regression on assay-wise complete
cases; analyte z-scored within complete cases so effects are OR per SD;
Benjamini-Hochberg FDR within each endpoint family.

Outputs (results/nmr_association_screen/):
  - nmr_full_panel_association.tsv   long-format per-analyte-per-endpoint rows
  - nmr_screen_summary.tsv           per-endpoint n analytes / n FDR<0.05
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from lib import config  # noqa: E402

TABLE_EXPORTER_DIR = Path(os.environ.get(
    "TABLE_EXPORTER_DIR", Path(config.DATA_DIR) / "table_exporter"))
EXPORTS_DIR = Path(os.environ.get(
    "EXPORTS_DIR", Path("/home/qiao/biobank/UKB_RAP/exports")))
OUT_DIR = Path(config.RESULTS_DIR) / "nmr_association_screen"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HF_CODES = ("I50",)
MI_CODES = ("I21", "I22")
MANIFEST = Path(config.RESULTS_DIR) / "v8_revision_2026-09-29" / "nmr_assay_manifest.json"


def is_nmr_field(col: str) -> bool:
    if not col.startswith("p"):
        return False
    parts = col[1:].split("_")
    return len(parts) >= 2 and parts[0].isdigit()


def derive_endpoints(pheno: pd.DataFrame) -> pd.DataFrame:
    """Any HF / Any MI flags from p41270 ICD-10 string column."""
    import re
    dx = pheno["participant.p41270"].fillna("").apply(
        lambda s: re.findall(r'"([A-Z]\d+[A-Z0-9]*)"', str(s)))
    out = pd.DataFrame({"eid": pheno["participant.eid"]})
    for name, codes in (("any_hf", HF_CODES), ("any_mi", MI_CODES)):
        out[name] = dx.apply(lambda xs: any(
            any(x.startswith(c) for c in codes) for x in xs))
    return out


def main() -> None:
    cases = pd.read_csv(TABLE_EXPORTER_DIR / "nmr_olink_hfmi_cases.csv", low_memory=False)
    ctrls = pd.read_csv(TABLE_EXPORTER_DIR / "nmr_olink_controls.csv", low_memory=False)
    df = pd.concat([cases, ctrls], ignore_index=True)
    import json
    manifest = json.loads(MANIFEST.read_text())["fields"]
    analyte_names = dict(manifest) if not isinstance(manifest, list) else manifest
    nmr_cols = [c for c in df.columns if c in analyte_names]
    print(f"[load] jointly-assayed {df.shape[0]} participants; {len(nmr_cols)} NMR fields")

    pheno = pd.read_csv(EXPORTS_DIR / "hf_mi_pheno_min" / "phenotypes.csv", low_memory=False)
    endpoints = derive_endpoints(pheno)
    pheno = pheno.rename(columns={
        "participant.eid": "eid", "participant.p31": "sex",
        "participant.p21022": "age", "participant.p21001_i0": "bmi"})
    pheno = pheno[["eid", "sex", "age", "bmi"]].merge(endpoints, on="eid", how="left")
    df = df.merge(pheno, on="eid", how="left")
    for c in ["sex", "age", "bmi"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    print(f"[merge] endpoints+ covariates merged; "
          f"any_hf={int(df['any_hf'].sum())} any_mi={int(df['any_mi'].sum())}")

    rows = []
    for ep, label in (("any_hf", "HF"), ("any_mi", "MI")):
        for col in nmr_cols:
            nm = analyte_names.get(col, col)
            sub = df[["eid", col, "age", "sex", "bmi", ep]].dropna()
            sub = sub[sub[col].notna()]
            n = len(sub)
            n_case = int(sub[ep].sum())
            if n < 500 or n_case < 20 or sub[col].std() == 0:
                rows.append({"analyte": col, "name": nm, "endpoint": label, "n": n,
                             "n_case": n_case, "beta": np.nan, "se": np.nan,
                             "z": np.nan, "p": np.nan, "OR_per_SD": np.nan,
                             "OR_lo95": np.nan, "OR_hi95": np.nan,
                             "status": "skipped"})
                continue
            z_analyte = (sub[col] - sub[col].mean()) / sub[col].std()
            X = sm.add_constant(pd.DataFrame({
                "analyte": z_analyte, "age": sub["age"],
                "sex": sub["sex"], "bmi": sub["bmi"]}))
            try:
                fit = sm.Logit(sub[ep].astype(int), X).fit(disp=0)
                b, se = fit.params["analyte"], fit.bse["analyte"]
                rows.append({"analyte": col, "name": nm, "endpoint": label, "n": n,
                             "n_case": n_case, "beta": b, "se": se,
                             "z": b / se, "p": fit.pvalues["analyte"],
                             "OR_per_SD": np.exp(b),
                             "OR_lo95": np.exp(b - 1.96 * se),
                             "OR_hi95": np.exp(b + 1.96 * se),
                             "status": "ok"})
            except Exception as e:
                rows.append({"analyte": col, "name": nm, "endpoint": label, "n": n,
                             "n_case": n_case, "beta": np.nan, "se": np.nan,
                             "z": np.nan, "p": np.nan, "OR_per_SD": np.nan,
                             "OR_lo95": np.nan, "OR_hi95": np.nan,
                             "status": f"fail:{type(e).__name__}"})
        print(f"[screen] {label} done")

    res = pd.DataFrame(rows)
    for label in ("HF", "MI"):
        mask = res["endpoint"].eq(label) & res["p"].notna()
        p = res.loc[mask, "p"].sort_values()
        m = len(p)
        thresh = 0.05 * np.arange(1, m + 1) / m
        passed = p.values <= thresh
        cutoff = p.values[passed].max() if passed.any() else 0.0
        res.loc[mask, "fdr"] = np.nan
        # standard BH adjusted q via statsmodels
        from statsmodels.stats.multitest import multipletests
        res.loc[mask, "fdr"] = multipletests(res.loc[mask, "p"], method="fdr_bh")[1]
        print(f"[fdr] {label}: {m} tested, {int((res.loc[mask,'fdr']<0.05).sum())} FDR<0.05")

    out = OUT_DIR / "nmr_full_panel_association.tsv"
    res.to_csv(out, sep="\t", index=False)
    summ = (res.groupby("endpoint")
              .agg(n_tested=("p", lambda s: int(s.notna().sum())),
                   n_fdr05=("fdr", lambda s: int((s < 0.05).sum())),
                   n_skipped=("status", lambda s: int((s != "ok").sum())))
              .reset_index())
    summ.to_csv(OUT_DIR / "nmr_screen_summary.tsv", sep="\t", index=False)
    print(f"[done] -> {out}")


if __name__ == "__main__":
    main()

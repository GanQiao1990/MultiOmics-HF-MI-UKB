#!/usr/bin/env python3
"""Repackage the iMetaMed v12 Supporting Information workbook and table index.

One explicit manifest drives everything, so the shipped package cannot drift
from the analysis artifacts:

  1. sync   — canonical TSV -> manuscript/supplementary/TableS*.tsv
  2. xlsx   — derive any missing per-table .xlsx companion
  3. build  — rewrite Supporting_Information_Tables.xlsx (Index sheet first,
              then one sheet per manifest row) and Current_V8_Table_Index.{tsv,md}
  4. --check — citation gate: every `Table S*` cited in the working manuscript
              must have a shipped sheet, and every shipped sheet must be cited.

Derived views are generated, never hand-maintained. Usage:

  python3 scripts/127_package_si_workbook_v12.py           # sync + build
  python3 scripts/127_package_si_workbook_v12.py --check   # citation gate only
"""
from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT / "manuscript" / "supplementary"
RESULTS_V9 = ROOT / "results" / "v9_sensitivity"
RESULTS_V8 = ROOT / "results" / "v8_revision_2026-09-29"
RESULTS_V830 = ROOT / "results" / "v8_revision_2026-09-30"
RESULTS_EPI = ROOT / "results" / "epidemiology"
LEGACY = SUPP / "_legacy"
MANUSCRIPT_MD = (
    ROOT / "manuscript" / "imetaMed_v1" / "MultiOmics_HF_MI_UKB_iMetaMed_v12_working.md"
)
WORKBOOK = (
    ROOT / "manuscript" / "imetaMed_v1" / "Supporting_Information_Tables.xlsx"
)
INDEX_TSV = SUPP / "Current_V8_Table_Index.tsv"
INDEX_MD = SUPP / "Current_V8_Table_Index.md"

EXPLORATORY = "current_exploratory"
SECONDARY = "secondary_internal"
HISTORICAL = "historical_passer_support"

# (table_ref, sheet_name, ship_filename, canonical_source, role)
# canonical_source=None -> the supplementary file itself is canonical.
MANIFEST = [
    ("S1c", "S1c_panel_crosswalk",
     "TableS1c_exploratory_shap_panel_crosswalk_v8_corrected.tsv",
     LEGACY / "TableS1c_exploratory_shap_panel_crosswalk_v8_corrected.tsv", SECONDARY),
    ("S2a", "S2a_secondary_coefficients",
     "TableS2a_nine_analyte_panel_coefficients_v8_corrected.tsv", None, SECONDARY),
    ("S2b", "S2b_secondary_metrics",
     "TableS2b_endpoint_model_metrics.tsv", None, SECONDARY),
    ("S2d", "S2d_secondary_calibration",
     "TableS2d_any_hf_calibration_decision.tsv", None, SECONDARY),
    ("S2f", "S2f_secondary_omissions",
     "TableS2f_nine_feature_results_v8_corrected.tsv", None, SECONDARY),
    ("S2g", "S2g_secondary_nested",
     "TableS2g_any_hf_nested_comparators.tsv", None, SECONDARY),
    ("S2h", "S2h_secondary_composite",
     "TableS2h_hfmi_selection_and_test.tsv", None, SECONDARY),
    ("S2i", "S2i_exclusion",
     "TableS2i_clean_holdout_anyhf.tsv", None, SECONDARY),
    ("S2j", "S2j_NMR_ratio",
     "TableS2j_paired_NMR_lipid_increment.tsv", None, SECONDARY),
    ("S3", "S3_HFMI_candidates",
     "TableS3_hfmi_endpoint_candidates.tsv", None, EXPLORATORY),
    ("S5b", "S5b_coverage",
     "TableS5b_hfmi_coloc_coverage.tsv", None, EXPLORATORY),
    ("S6c", "S6c_FinnGen",
     "TableS6c_FinnGen_candidate_crosswalk.tsv", None, HISTORICAL),
    ("S6d", "S6d_native_coloc",
     "TableS6d_native_coloc_family.tsv", None, EXPLORATORY),
    ("S6e", "S6e_susie_coloc",
     "TableS6e_coloc_susie_summary.tsv", None, EXPLORATORY),
    ("S8", "S8_cohort",
     "TableS8_epidemiology_baseline.tsv", RESULTS_EPI / "TableS8_epidemiology_baseline.tsv", SECONDARY),
    ("S8b", "S8b_prevalence",
     "TableS8b_prevalence_by_age_sex.tsv", RESULTS_EPI / "TableS8b_prevalence_by_age_sex.tsv", SECONDARY),
    ("S8c", "S8c_epidemiology",
     "TableS8c_associations.tsv", RESULTS_EPI / "TableS8c_associations.tsv", SECONDARY),
    ("S9", "S9_posthoc_shap",
     "TableS9_posthoc_shap_v8_corrected.tsv",
     LEGACY / "TableS9_posthoc_shap_v8_corrected.tsv", SECONDARY),
    ("S12", "S12_secondary_L1_stability",
     "TableS12_l1_selection_bootstrap.tsv", None, SECONDARY),
    ("S14b", "S14b_native_credentialing",
     "TableS14b_native_credentialing.tsv", None, EXPLORATORY),
    ("S15b", "S15b_native_strong_MR",
     "TableS15b_native_strong_MR.tsv", None, EXPLORATORY),
    ("S15c", "S15c_min3IV_MR",
     "TableS15c_native_strong_MR_min3IV.tsv", None, EXPLORATORY),
    ("S16", "S16_assay_mapping",
     "TableS16_current_gene_assay_mapping.tsv",
     RESULTS_V8 / "current_gene_assay_mapping.tsv", EXPLORATORY),
    ("S17", "S17_enrichment",
     "TableS17_endpoint_matched_enrichment.tsv",
     RESULTS_V8 / "endpoint_matched_enrichment.tsv", EXPLORATORY),
    ("S18", "S18_overall_stability",
     "TableS18_complete_feature_SHAP_stability.tsv",
     RESULTS_V8 / "primary_shap_stability.tsv", EXPLORATORY),
    ("S18b", "S18b_topK_overlap",
     "TableS18b_full_feature_topK_genetic_overlap.tsv",
     RESULTS_V8 / "primary_topK_genetic_overlap_curve.tsv", EXPLORATORY),
    ("S19", "S19_annotation_census",
     "TableS19_hfmi233_external_annotation_census.tsv", None, EXPLORATORY),
    ("S20", "S20_modality_metrics",
     "TableS20_matched_modality_metrics.tsv",
     RESULTS_V830 / "TableS20_matched_modality_metrics.tsv", EXPLORATORY),
    ("S20b", "S20b_paired_increments",
     "TableS20b_paired_modality_increments.tsv",
     RESULTS_V830 / "TableS20b_paired_modality_increments.tsv", EXPLORATORY),
    ("S20c", "S20c_class_metrics",
     "TableS20c_modality_class_metrics.tsv",
     RESULTS_V830 / "TableS20c_modality_class_metrics.tsv", EXPLORATORY),
    ("S21", "S21_class_SHAP",
     "TableS21_class_specific_SHAP.tsv",
     RESULTS_V830 / "TableS21_class_specific_SHAP.tsv", EXPLORATORY),
    ("S21b", "S21b_training_correlations",
     "TableS21b_training_correlated_alternatives.tsv",
     RESULTS_V830 / "TableS21b_training_correlated_alternatives.tsv", EXPLORATORY),
    ("S21c", "S21c_removal_refits",
     "TableS21c_contribution_removal_refits.tsv",
     RESULTS_V830 / "TableS21c_contribution_removal_refits.tsv", EXPLORATORY),
    ("S22", "S22_increment_sensitivity",
     "TableS22_modality_increment_sensitivity.tsv",
     RESULTS_V9 / "TableS22_modality_increment_sensitivity.tsv", EXPLORATORY),
    ("S22b", "S22b_block_permutation",
     "TableS22b_block_permutation.tsv",
     RESULTS_V9 / "block_permutation.tsv", EXPLORATORY),
    ("S22d", "S22d_comorbidity_comparator",
     "TableS22d_comorbidity_comparator.tsv",
     RESULTS_V9 / "TableS22d_comorbidity_comparator.tsv", EXPLORATORY),
    ("S22e", "S22e_nmr_decomposition",
     "TableS22e_nmr_decomposition_increments.tsv",
     RESULTS_V9 / "TableS22e_nmr_decomposition_increments.tsv", EXPLORATORY),
    ("S22f", "S22f_module_permutation",
     "TableS22f_nmr_module_permutation.tsv",
     RESULTS_V9 / "TableS22f_nmr_module_permutation.tsv", EXPLORATORY),
    ("S22g", "S22g_redundancy_localization",
     "TableS22g_redundancy_localization.tsv",
     RESULTS_V9 / "TableS22g_redundancy_localization.tsv", EXPLORATORY),
    ("S22h", "S22h_subclass_matrix",
     "TableS22h_nmr_subclass_shap_matrix.tsv",
     RESULTS_V9 / "TableS22h_nmr_subclass_shap_matrix.tsv", EXPLORATORY),
    ("S22i", "S22i_nonlipoprotein",
     "TableS22i_nmr_nonlipoprotein_effectors.tsv",
     RESULTS_V9 / "TableS22i_nmr_nonlipoprotein_effectors.tsv", EXPLORATORY),
    ("S23", "S23_binary_ceilings",
     "TableS23_binary_endpoint_ceilings.tsv",
     RESULTS_V9 / "binary_endpoint_ceilings.tsv", EXPLORATORY),
    ("S24", "S24_genetic_tiers",
     "TableS24_genetic_evidence_tiers.tsv",
     RESULTS_V9 / "Table_genetic_evidence_tiers.tsv", EXPLORATORY),
    ("S25", "S25_direction_concordance",
     "TableS25_direction_concordance.tsv",
     RESULTS_V9 / "direction_concordance.tsv", EXPLORATORY),
    ("S25b", "S25b_mapping_attrition",
     "TableS25b_mapping_attrition.tsv",
     RESULTS_V9 / "mapping_attrition.tsv", EXPLORATORY),
    ("S26", "S26_thresholdfree",
     "TableS26_thresholdfree_correspondence.tsv",
     RESULTS_V9 / "correspondence_thresholdfree.tsv", EXPLORATORY),
    ("S26b", "S26b_correspondence_claim_graph",
     "TableS26b_correspondence_claim_graph.tsv",
     RESULTS_V9 / "correspondence_claim_graph.tsv", EXPLORATORY),
    ("S27", "S27_multiplicity_family",
     "TableS27_multiplicity_increments.tsv",
     RESULTS_V9 / "TableS27_multiplicity_increments.tsv", EXPLORATORY),
    ("S28", "S28_pwas_global_fdr",
     "TableS28_pwas_global_fdr.tsv",
     RESULTS_V9 / "TableS28_pwas_global_fdr.tsv", EXPLORATORY),
    ("S28b", "S28b_finngen_global_fdr",
     "TableS28b_pwas_finngen_global_fdr.tsv",
     RESULTS_V9 / "TableS28b_pwas_finngen_global_fdr.tsv", EXPLORATORY),
    ("S29", "S29_globalfdr_mapping",
     "TableS29_globalfdr_gene_assay_mapping.tsv", None, EXPLORATORY),
    ("S30", "S30_globalfdr_enrichment",
     "TableS30_globalfdr_endpoint_matched_enrichment.tsv", None, EXPLORATORY),
    ("S31", "S31_olink_assoc_panel",
     "TableS31_olink_full_panel_association.tsv",
     ROOT / "results" / "v18_global_fdr" / "globalfdr_full_panel_association_annotated.tsv", EXPLORATORY),
    ("S32", "S32_nmr_assoc_panel",
     "TableS32_nmr_full_panel_association.tsv",
     ROOT / "results" / "nmr_association_screen" / "nmr_full_panel_association.tsv", EXPLORATORY),
    ("S22d2", "S22d2_comorbidity_exclHFcodes",
     "TableS22d2_comorbidity_comparator_exclHFcodes.tsv",
     RESULTS_V9 / "TableS22d2_comorbidity_comparator_exclHFcodes.tsv", EXPLORATORY),
    ("S34", "S34_genelevel_enrichment",
     "TableS34_genelevel_enrichment.tsv", None, EXPLORATORY),
    ("S35", "S35_coloc_MR_ledger",
     "TableS35_coloc_MR_ledger.tsv", None, EXPLORATORY),
    ("S36", "S36_analysis_denominators",
     "TableS36_analysis_denominators.tsv", None, EXPLORATORY),
    ("S37", "S37_oof_paired_increments",
     "TableS37_oof_paired_increments.tsv",
     RESULTS_V9 / "TableS37_oof_paired_increments.tsv", EXPLORATORY),
    ("S38", "S38_alphagenome_variant_hits",
     "TableS38_alphagenome_atlas_variant_hits.tsv", None, EXPLORATORY),
    ("S39", "S39_plasma_mr_concordance",
     "TableS39_alphagenome_plasma_mr_concordance.tsv", None, EXPLORATORY),
    ("S40", "S40_tag_vs_functional",
     "TableS40_alphagenome_tag_vs_functional.tsv", None, EXPLORATORY),
    ("S41", "S41_metabolome_bridge",
     "TableS41_alphagenome_metabolome_bridge.tsv", None, EXPLORATORY),
    ("S42", "S42_alphagenome_overlap_genes",
     "TableS42_alphagenome_overlap_gene_scores.tsv",
     RESULTS_V8 / "alphagenome_overlap_gene_summary.tsv", EXPLORATORY),
]

INDEX_MD_PREAMBLE = """# Current table index — v8/v9/v12, updated {date}

All analyses are exploratory; the clinical evaluations reuse internal partitions. S6c is historical-passer FinnGen candidate support (13 rows; it predates the added IGFBP3–MI test and is not colocalization replication); the revised 14-test FinnGen status is in S14b/S15b. S6d is current native-effect colocalization and S6e the SuSiE multi-signal sensitivity. S14b is the per-gene credentialing summary (FinnGen/coloc/MR status by gene–endpoint); S15b/S15c carry the strong-instrument MR estimates (S15c restricted to tests with at least three instruments). S27 is the complete increment-multiplicity family with family-wide Benjamini–Hochberg and Holm adjustment; S28/S28b are the pooled dual-endpoint PWAS candidate tables (HERMES2/Hartiala and FinnGen R13); S29/S30 are the pooled-FDR analogues of the S16/S17 mapping and enrichment tables. S31 is the complete age/sex/BMI-adjusted logistic-regression panel for the 2,920 qualifying Olink assays against each endpoint; S32 is the identically designed mirror screen for the 251 baseline NMR analytes (script 128, added 2026-11-09). Editor round-2 additions: S22d2 is the comorbidity comparator with HF-encoding ICD groups I11/I13 excluded (script 130); S34 is the gene-level enrichment sensitivity (any-assay rule); S35 is the per-test coloc/SuSiE/MR audit ledger; S36 tabulates endpoint-by-analysis denominators; S37 is the paired out-of-fold increment analysis under nested CV (script 132). S38–S41 are the AlphaGenome sequence-annotation tables (Atlas aggregate variant hits, plasma–MR directional concordance, tag-versus-functional scores at the coloc passers, and the metabolome bridge; added 2026-11-13). S42 scores the lead cis-pQTL of each gene shared by the classifier top-200 ranking and the endpoint PWAS candidate lists (overlap genes; added 2026-11-17). S1c/S9 are retained as secondary-internal artifacts documenting the manifest-verified field-label correction (the p23606_i0 phenylalanine-to-VLDL-lipid-ratio relabeling). Historical S6b_hfmi/S14/S15 remain local sensitivities, and are not used in the main genetic figure.

Non-indexed `TableS*` files—including the earlier four-class benchmark artifacts S1e/S1f/S1i (which record a superseded confusion matrix and AUC), reconstructed-scale S6b, original-direction S14/S15 and unsuffixed CAD/HF tables—are quarantined under `supplementary/_legacy/` and are not part of the current package.

"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync_sources() -> list[str]:
    """Copy canonical TSVs into supplementary/ where they differ."""
    moved = []
    for ref, _sheet, fname, src, _role in MANIFEST:
        if src is None:
            continue
        dest = SUPP / fname
        if not src.exists():
            sys.exit(f"MISSING canonical source for {ref}: {src}")
        if not dest.exists() or sha256(src) != sha256(dest):
            shutil.copyfile(src, dest)
            moved.append(f"{ref}: {src.relative_to(ROOT)} -> supplementary/{fname}")
    return moved


def derive_xlsx() -> list[str]:
    made = []
    for ref, _sheet, fname, _src, _role in MANIFEST:
        tsv = SUPP / fname
        xlsx = tsv.with_suffix(".xlsx")
        if not tsv.exists():
            sys.exit(f"MISSING shipped table for {ref}: {tsv}")
        if not xlsx.exists():
            pd.read_csv(tsv, sep="\t").to_excel(xlsx, index=False)
            made.append(xlsx.name)
    return made


def build_workbook_and_index() -> None:
    index_rows = []
    for ref, sheet, fname, _src, role in MANIFEST:
        p = SUPP / fname
        index_rows.append(dict(sheet=sheet, filename=fname, role=role,
                               sha256=sha256(p), ref=ref))
    with pd.ExcelWriter(WORKBOOK, engine="openpyxl") as w:
        pd.DataFrame(index_rows)[["sheet", "filename", "role", "sha256"]].to_excel(
            w, sheet_name="Index", index=False)
        for _i, (ref, sheet, fname, _s, _r) in enumerate(MANIFEST):
            assert len(sheet) <= 31, f"sheet name too long: {sheet}"
            df = pd.read_csv(SUPP / fname, sep="\t")
            df.to_excel(w, sheet_name=sheet, index=False)
            print(f"  {sheet:<32} {len(df):>7,} rows   {fname}")
    tsv = pd.DataFrame(index_rows)[["sheet", "filename", "role", "sha256"]]
    tsv.to_csv(INDEX_TSV, sep="\t", index=False)
    from datetime import date
    md = [INDEX_MD_PREAMBLE.format(date=date.today().isoformat()),
          "| Workbook sheet | Exact source filename | Role |", "|---|---|---|"]
    md += [f"| {r['sheet']} | `{r['filename']}` | {r['role']} |"
           for r in index_rows]
    INDEX_MD.write_text("\n".join(md) + "\n")
    print(f"workbook: {WORKBOOK.name} ({WORKBOOK.stat().st_size:,} bytes, "
          f"{len(MANIFEST)} tables + Index)")
    print(f"index: {INDEX_TSV.name} + {INDEX_MD.name}")


RANGE_RE = re.compile(r"(?<![A-Za-z_])S(\d+)([a-z])?\s*[–\-]\s*S?(\d+)?([a-z])?")
REF_RE = re.compile(r"(?<![A-Za-z_])S(\d+)([a-z][a-z0-9]*)?")


def _expand_range(m: re.Match) -> list[str]:
    n1, s1, n2, s2 = int(m.group(1)), m.group(2) or "", m.group(3), m.group(4) or ""
    if n2 is None and s2:  # S22e–f  ->  S22e, S22f
        return [f"S{n1}{chr(c)}" for c in range(ord(s1), ord(s2) + 1)]
    n2i = int(n2) if n2 else n1
    if n2i == n1 and s1 and s2:  # S2a–S2j  ->  S2a..S2j
        return [f"S{n1}{chr(c)}" for c in range(ord(s1), ord(s2) + 1)]
    refs = []
    for n in range(n1, n2i + 1):  # S16–S18b -> S16,S17,S18,S18b
        refs.append(f"S{n}")
        if n == n1 and s1:
            refs.append(f"S{n}{s1}")
        if n == n2i and s2:
            refs.append(f"S{n}{s2}")
    return refs


def extract_citations(md_text: str) -> set[str]:
    """All Table S* refs cited in the manuscript (ranges and slash lists expanded)."""
    cited: set[str] = set()
    for line in md_text.splitlines():
        if "Table" not in line:
            continue
        line = re.sub(r"Figure\s*S\d+\w*", "", line)
        for rm in RANGE_RE.finditer(line):
            cited.update(_expand_range(rm))
        for rm in REF_RE.finditer(RANGE_RE.sub(" ", line)):
            cited.add(f"S{rm.group(1)}{rm.group(2) or ''}")
    return cited


def check() -> int:
    cited = extract_citations(MANUSCRIPT_MD.read_text())
    manifest_refs = {row[0] for row in MANIFEST}
    missing = sorted(cited - manifest_refs)
    uncited = sorted(manifest_refs - cited)
    ok = True
    print(f"cited refs in manuscript: {len(cited)}; manifest sheets: {len(manifest_refs)}")
    if missing:
        ok = False
        print("CITED BUT NOT SHIPPED:", ", ".join(missing))
    if uncited:
        ok = False
        print("SHIPPED BUT UNCITED:", ", ".join(uncited))
    shipped_files = {p.name for p in SUPP.glob("TableS*.tsv")}
    manifest_files = {row[2] for row in MANIFEST}
    stray = sorted(shipped_files - manifest_files)
    if stray:
        print("advisory — unregistered TableS*.tsv in supplementary/:")
        for f in stray:
            print("   ", f)
    if ok:
        print("CHECK PASS: every cited table is shipped; every shipped table is cited.")
    return 0 if ok else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="citation-coverage gate only (reads md + manifest)")
    args = ap.parse_args()
    if args.check:
        sys.exit(check())
    moved = sync_sources()
    if moved:
        print("synced canonical -> supplementary/:")
        for m in moved:
            print("  ", m)
    made = derive_xlsx()
    if made:
        print("derived xlsx companions:", ", ".join(made))
    build_workbook_and_index()


if __name__ == "__main__":
    main()

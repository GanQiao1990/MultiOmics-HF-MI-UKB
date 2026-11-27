# MultiOmics-HF-MI-UKB

Core analysis code for the manuscript:

**Plasma Protein and Metabolic Marker Contributions to Heart Failure and Myocardial Infarction Diagnoses in UK Biobank: A Multi-Omics Analysis**

## Scope of this repository

This repository currently contains the **18 core analysis scripts** implementing the analyses reported in the main text and Supplementary Tables. It is a transparency/review package assembled from the submission staging tree on 2026-11-27.

These scripts are **not standalone runnable**. They expect the controlled UK Biobank analysis environment, exported aggregate tables, assay manifests, reference panels, and local pipeline artifacts. **No participant-level UK Biobank data, participant IDs, restricted matrices, or controlled exports are included or may be committed.**

The complete 177-script pipeline is retained in the controlled analysis environment; this repository is the curated core subset for manuscript review and release preparation.

## Repository layout

### `classification/` — cohort, model, evaluation

| script | produces |
|---|---|
| `28_build_incident_cvd_cohort.py` | 52,995-participant joint cohort; controls / HF-only / MI-only / HF+MI classes |
| `114_incident_only_refit.py` | shared model machinery: feature matrix (3,174 features), fixed 80/20 split (7,445/1,862), bootstrap CIs — imported as `inc` by downstream scripts |
| `122_fullcohort_nested_cv.py` | full-cohort 5-fold outer × 3-fold inner nested CV (macro-AUC 0.649 / 0.787 / 0.723 / 0.789) |
| `132_oof_paired_increments.py` | paired OOF increments with bootstrap CIs and TOST (−0.00048 fixed split; +0.0047 full cohort) |

### `interpretation/` — SHAP, NMR decomposition, redundancy, screens

| script | produces |
|---|---|
| `103_figure1_primary_shap_stability.py` | primary four-class SHAP ranking + bootstrap stability (NT-proBNP, age, GDF15, renin leaders; Figure 2) |
| `119_nmr_block_decomposition.py` | NMR block decomposition 251 = 170 absolute + 81 derived; module-level increments (Table S22e–f) |
| `120_cross_platform_redundancy.py` | correlation-guided protein-removal probes for the bounded NMR increment |
| `128_nmr_association_screen.py` | per-analyte NMR association screen, BH-FDR per endpoint (Table S32; Figure S8) |

### `genetics/` — BLISS-PWAS, colocalization, Mendelian randomization

| script | produces |
|---|---|
| `31_endpoint_pwas_meta_analysis.py` | endpoint-specific BLISS-PWAS aggregation across six imputation models; ACAT dependence-allowed combination (Table S3; 10,908 tests) |
| `32_cis_coloc_mr.py` | locus-level cis-colocalization + cis-MR + Steiger directionality (Tables S6, S15) |
| `35_v17_ld_mr_susie.py` | LD-aware MR three-method suite + SuSiE-style fine-mapping |
| `111_v9_genetic_evidence_tiers.py` | formalized genetic evidence layering across BLISS/coloc/MR/Open Targets tiers |
| `113_v9_ukb_bliss_interface.py` | UKB↔BLISS interface: direction-of-effect concordance, mapping attrition audit, threshold-free correspondence |
| `125_coloc_susie.py` | coloc.susie fine-mapping for grid/permutation passers + FES/LPA (Table S6d support) |

### `alphagenome/` — sequence-model regulatory annotation (Figure 6, Tables S38–S42)

| script | produces |
|---|---|
| `alphagenome_scan.py` | AlphaGenome variant-effect scanning (AVI_SCORE + RNA_SEQ tracks) |
| `bridge_analysis.py` | plasma–genetical–metabolome bridge analyses (Tables S39, S41) |
| `133_alphagenome_regulatory_figure_arial.py` | Figure 6 rendering with project Arial fonts |

### `packaging/`

| script | produces |
|---|---|
| `127_package_si_workbook_v12.py` | Supporting Information workbook + table index (Tables S1–S42 family) |

## Data access

Individual-level UK Biobank data are controlled-access and were analyzed under approved UK Biobank Application 198575. Qualified researchers must apply directly to UK Biobank. This repository contains code only.

## Release status

- Current visibility: private preparation repository.
- Planned release tag: `v1.0.0` after author approval.
- Zenodo archival DOI: pending; do not cite a DOI until it has been minted and backfilled into the manuscript.

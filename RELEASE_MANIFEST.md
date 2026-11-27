# Release manifest — MultiOmics-HF-MI-UKB

Prepared: 2026-11-27
Source staging tree: `/home/qiao/biobank/UKB_RAP/integrated_reportv3/submission/iMeta_2026/UPLOAD_20261118/code`

## Scope

- 18 core analysis scripts for manuscript review/release preparation.
- No participant-level UK Biobank data, IDs, restricted matrices, result exports, or controlled data files are included.
- Scripts are transparency artifacts, not standalone runnable pipeline copies; they require controlled inputs and reference resources.

## Pre-commit audit

- Python AST syntax parse: 18/18 pass.
- Secret-pattern scan: 0 hits for GitHub tokens, private keys, AWS keys, or generic hard-coded secret assignments.
- Data-file scan: 0 CSV/TSV/XLSX/parquet/VCF/plink/h5ad-like files present.
- SHA-256 comparison with staged source files: 18/18 identical at copy time.

## File hashes (SHA-256)

| file | sha256 |
|---|---|
| `alphagenome/133_alphagenome_regulatory_figure_arial.py` | `8c4225c4ac39cc05505ac02771dd5fe3abae5e749f6d0990d055de24f2e66f2e` |
| `alphagenome/alphagenome_scan.py` | `b446625719ff40bb816d799aec304bdbb1c2b6e27da9ffd402c01fd7ea227857` |
| `alphagenome/bridge_analysis.py` | `ce3852c16eb3cc63a0a6f88608e5fe585106a1e6b05d34b1b68effeb46ca094b` |
| `classification/114_incident_only_refit.py` | `d8ca3095b5404ce47da8d295a90eeaea10dcdcc8984bfac3ee94614d224f9f56` |
| `classification/122_fullcohort_nested_cv.py` | `fcf286d1715f6ddbd5406a0d16d09cb9362e099e65d5b938993d05cf9d8d5cd6` |
| `classification/132_oof_paired_increments.py` | `0d2e52781dc2f2ec3ed92bffcb689609c62748ca74cc9cb769744a87ac028f61` |
| `classification/28_build_incident_cvd_cohort.py` | `0b0e34352d02bb09a5b88f550812366443a3b08aef584bba50bcf54465c150d9` |
| `genetics/111_v9_genetic_evidence_tiers.py` | `8cce147d4e295fb9ca3f4d60191adf63d7c87808a2066ad03c8a051de5fc232e` |
| `genetics/113_v9_ukb_bliss_interface.py` | `542b03f50983ce4b0b9b3a3b3af92498fa45f355ccd9210fe40af5b8b5e92268` |
| `genetics/125_coloc_susie.py` | `2de5b4eb41a661234fb4475a7db66fa87d6200bd3af45af2b3daa8af2ce1cac0` |
| `genetics/31_endpoint_pwas_meta_analysis.py` | `50bfb01a48d40e454374e73f97352e6192f94dd85e58546b3e120e2138728b0d` |
| `genetics/32_cis_coloc_mr.py` | `95f0e2234b5a25980c14e2c16ecf275f53c1c24da7bb0494166ccfffcd342cbe` |
| `genetics/35_v17_ld_mr_susie.py` | `486c594549534b67f3ecd7ee65435c6df0f8c052d6126254e64274af44239192` |
| `interpretation/103_figure1_primary_shap_stability.py` | `759220829244167338fa7966b70d96e835329bc9dc290e8d0aec66d976513711` |
| `interpretation/119_nmr_block_decomposition.py` | `2c8972149187e978b335bd7d87cc14f24083edd76f091c1662061242a40c344d` |
| `interpretation/120_cross_platform_redundancy.py` | `9769af167449bda4fdcde3a38551df972af9b4b2e0b1e7aa15c61847ec66d964` |
| `interpretation/128_nmr_association_screen.py` | `f501293887134a1cb4f233e1008e10fe11669dafeafd6635636870946f8edbcb` |
| `packaging/127_package_si_workbook_v12.py` | `55375e65eece51491eee24fe095d61ef232cd7131373edd1819fe970ebdfa03f` |

## Release status

- Repository visibility at preparation: private.
- Planned release tag after author approval: `v1.0.0`.
- Zenodo DOI: pending; do not cite until minted.

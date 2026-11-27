#!/usr/bin/env python3
"""V9 UKB<->BLISS interface enhancement package.

A  Direction-of-effect concordance: sign(plasma beta) vs sign(MR beta_log_OR)
   for coloc/MR-layer genes with mapped plasma assays.
B  Mapping attrition audit: 233 BLISS candidates -> exact-assay coverage.
C  Threshold-free correspondence: GSEA-style running enrichment on the
   signed plasma-association ranking + bidirectional conditional rates.
D  Permutation negative control: empirical null for the hypergeometric fold.
E  Correspondence claim-graph exported as an auditable table.

Inputs (all existing):
  manuscript/supplementary/TableS3_hfmi_endpoint_candidates.tsv
  manuscript/supplementary/TableS16_current_gene_assay_mapping.tsv
  manuscript/supplementary/TableS14b_native_credentialing.tsv
  results/v8_revision_2026-09-29/full_panel_association_annotated.tsv
  results/v8_revision_2026-09-29/endpoint_matched_enrichment.tsv

Outputs -> results/v9_sensitivity/ and manuscript/supplementary/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/home/qiao/biobank/UKB_RAP/integrated_reportv3')
SUP = ROOT / 'manuscript' / 'supplementary'
RES = ROOT / 'results' / 'v8_revision_2026-09-29'
OUT = ROOT / 'results' / 'v9_sensitivity'
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(42)
N_PERM = 1000


def load():
  s16 = pd.read_csv(SUP / 'TableS16_current_gene_assay_mapping.tsv', sep='\t')
  s14 = pd.read_csv(SUP / 'TableS14b_native_credentialing.tsv', sep='\t')
  s3 = pd.read_csv(SUP / 'TableS3_hfmi_endpoint_candidates.tsv', sep='\t')
  pa = pd.read_csv(RES / 'full_panel_association_annotated.tsv', sep='\t')
  enr = pd.read_csv(RES / 'endpoint_matched_enrichment.tsv', sep='\t')
  return s16, s14, s3, pa, enr


# ---------------------------------------------------------------- A: direction
def direction_concordance(s14, s16, pa):
  gene2assay = (s16[s16.status == 'exact_qualifying']
                .set_index('gene')['assay'].to_dict())
  ep_map = lambda e: 'HF' if str(e).startswith('HF') else 'MI'
  pa_idx = pa.set_index(['protein', 'endpoint'])
  rows = []
  for _, r in s14.iterrows():
    ep = ep_map(r.endpoint)
    assay = gene2assay.get(r.gene)
    pr = pa_idx.loc[(assay, ep)] if assay and (assay, ep) in pa_idx.index else None
    pl_beta = float(pr.beta) if pr is not None else np.nan
    pl_fdr = float(pr.fdr) if pr is not None else np.nan
    mr_beta = r.beta_log_OR_per_protein_unit
    mr_beta = float(mr_beta) if pd.notna(mr_beta) else np.nan
    mr_q = float(r.MR_q_BH) if pd.notna(r.MR_q_BH) else np.nan
    if np.isnan(mr_beta):
      cls = 'unestimable_no_strong_IV'
    elif pr is None:
      cls = 'unmappable_assay'
    else:
      same = np.sign(pl_beta) == np.sign(mr_beta)
      pl_sig = pl_fdr < 0.05
      mr_sig = mr_q < 0.05
      if same and pl_sig and mr_sig:
        cls = 'concordant_sig'
      elif not same and pl_sig and mr_sig:
        cls = 'discordant_sig'
      elif not mr_sig:
        cls = 'mr_nonsig'
      else:
        cls = 'plasma_nonsig'
    rows.append(dict(
        gene=r.gene, endpoint=r.endpoint, assay=assay or '',
        plasma_beta=pl_beta, plasma_fdr=pl_fdr,
        mr_beta_log_OR=mr_beta, mr_q_BH=mr_q,
        coloc_min_pp_h4=r.min_pp_h4, coloc_perm_q=r.perm_q_grid,
        n_IV=r.n_IV, direction_concordant=(
            np.sign(pl_beta) == np.sign(mr_beta)
            if not (np.isnan(pl_beta) or np.isnan(mr_beta)) else ''),
        class_label=cls))
  df = pd.DataFrame(rows)
  df['interpretation_caveat'] = (
      'plasma association is prevalent-state; MR is a risk effect - '
      'discordance marks consequence-like markers, not proof of non-causality')
  return df


# -------------------------------------------------------- B: attrition audit
def attrition_audit(s16, pa, s3):
  km = s3.groupby('protein')['k_models'].max().to_dict()
  rows = []
  for ep, col in [('HF', 'HF_candidate'), ('MI', 'MI_candidate')]:
    cand = s16[s16[col] == True].copy()
    cand['k_models'] = cand.gene.map(km)
    sub = pa[pa.endpoint == ep]
    in_univ = set(sub[sub.in_endpoint_PWAS_universe == True].protein)
    mapped = cand[cand.status == 'exact_qualifying']
    unm = cand[cand.status != 'exact_qualifying']
    prim = mapped[mapped.assay.isin(in_univ)]
    rows.append(dict(
        endpoint=ep, n_candidates_total=len(cand),
        n_exact_qualifying=len(mapped),
        n_no_exact_assay=(cand.status == 'no_exact_assay').sum(),
        n_exact_not_qualifying=(cand.status == 'exact_not_qualifying').sum(),
        n_alias_rescued=0,
        n_in_endpoint_universe=len(prim),
        coverage_frac_total=round(len(prim) / len(cand), 4),
        unmapped_max_k_models=int(unm.k_models.max()) if len(unm) else '',
        mapped_min_k_models_ge4=int((mapped.gene.map(km) >= 4).sum()),
        note='unmapped all tested in <=3 BLISS models (SomaScan/deCODE arms only)'))
  return pd.DataFrame(rows)


# ---------------------------------------- C+D: threshold-free + permutation
def gsea_es(scores: np.ndarray, hit: np.ndarray) -> float:
  """Classic GSEA enrichment score, hits weighted by |score| (p=1)."""
  w = np.abs(scores) * hit
  wsum = w.sum()
  inc = np.where(hit == 1, w / wsum if wsum > 0 else 0.0, -1.0 / max((~hit.astype(bool)).sum(), 1))
  rs = np.cumsum(inc)
  return rs.max() if abs(rs.max()) >= abs(rs.min()) else rs.min()


def correspondence(pa, s16):
  gene2assay = (s16[s16.status == 'exact_qualifying']
                .set_index('gene')['assay'].to_dict())
  rows = []
  for ep in ['HF', 'MI']:
    sub = pa[(pa.endpoint == ep) & (pa.in_endpoint_PWAS_universe == True)].copy()
    M = len(sub)
    fdr_hit = (sub.fdr < 0.05).values
    K = int(fdr_hit.sum())
    for role, col in [('same_endpoint_primary', 'same_endpoint_candidate'),
                      ('union_secondary', 'union_candidate')]:
      cand = sub[sub[col] == True]
      N = len(cand)
      ov = int((cand.fdr < 0.05).sum())
      obs_fold = ov / (N * K / M) if N and K else np.nan
      # bidirectional conditionals
      p_fdr_given_cand = ov / N if N else np.nan
      p_cand_given_fdr = ov / K if K else np.nan
      base_rate = K / M
      # signed GSEA on sign(beta)*(-log10 p) ranked list
      s = np.sign(sub.beta.values) * (-np.log10(sub.p.clip(lower=1e-300).values))
      order = np.argsort(-s)
      hit_sorted = (sub[col].values[order]).astype(int)  # flags in the same ranked order as s[order]
      obs_es = gsea_es(s[order], hit_sorted)
      # permutation null: fold + ES under label permutation
      null_fold = np.empty(N_PERM)
      null_es = np.empty(N_PERM)
      for b in range(N_PERM):
        idx = RNG.permutation(M)
        null_hit_flags = np.zeros(M, dtype=int)
        null_hit_flags[idx[:N]] = 1  # random N of M are "candidates"
        null_ov = int((fdr_hit & (null_hit_flags == 1)).sum())
        null_fold[b] = null_ov / (N * K / M)
        null_es[b] = gsea_es(s[order], null_hit_flags[order])
      rows.append(dict(
          endpoint=ep, candidate_role=role, M_background=M,
          K_fdr_associated=K, N_mapped_candidates=N, overlap=ov,
          obs_fold=round(obs_fold, 4),
          null_fold_mean=round(float(null_fold.mean()), 4),
          null_fold_p95=round(float(np.quantile(null_fold, 0.95)), 4),
          fold_perm_p=round(float((null_fold >= obs_fold).mean()), 4),
          p_fdr_given_candidate=round(p_fdr_given_cand, 4),
          p_candidate_given_fdr=round(p_cand_given_fdr, 4),
          background_fdr_rate=round(base_rate, 4),
          gsea_es=round(obs_es, 4),
          gsea_null_mean=round(float(null_es.mean()), 4),
          gsea_null_p95=round(float(np.quantile(null_es, 0.95)), 4),
          gsea_perm_p=round(float((null_es >= obs_es).mean()), 4)))
  return pd.DataFrame(rows)


# ---------------------------------------------------------- E: claim graph
def claim_graph():
  rows = [
      dict(claim_id='corr_enrichment_mi',
           statement='BLISS same-endpoint MI candidates are enriched among FDR-associated plasma assays',
           premises='S3 MI primary candidates; plasma FDR<0.05 on joint Olink-PWAS universe',
           operation='one-sided hypergeometric + Holm across endpoints',
           evidence='TableS17 row MI/joint_Olink_PWAS/same_endpoint_primary',
           conclusion_scope='modest enrichment fold 1.32 on measurable candidates only',
           failure_modes='hard FDR cutoff; 27% candidate attrition; disease-associated proteins a priori GWAS-enriched'),
      dict(claim_id='corr_enrichment_hf',
           statement='No established HF enrichment at the same test',
           premises='S3 HF primary candidates; plasma FDR<0.05',
           operation='hypergeometric fold 1.15, Holm P=0.088',
           evidence='TableS17 row HF/joint_Olink_PWAS/same_endpoint_primary',
           conclusion_scope='absence of evidence, not evidence of absence (power-limited)',
           failure_modes='HF plasma screen half-saturated (1526/2797 FDR<0.05) limits test resolution'),
      dict(claim_id='corr_thresholdfree',
           statement='Count-level candidate enrichment persists under label permutation, but candidates do not concentrate at the top of the signed ranking',
           premises='signed plasma statistic rank; candidate labels aligned to ranked order',
           operation='GSEA running enrichment + 1000-label-permutation null',
           evidence='TableS26 gsea_es / gsea_perm_p / fold_perm_p',
           conclusion_scope='fold enrichment is a count-level fact, not an effect-size ranking fact',
           failure_modes='null still assumes exchangeable candidates; unmeasured candidates untestable'),
      dict(claim_id='corr_direction',
           statement='Direction concordance separates cause-like from consequence-like candidates',
           premises='plasma beta sign (prevalent) vs MR beta_log_OR sign (risk) on mapped assays',
           operation='sign comparison stratified by joint significance',
           evidence='TableS25_direction_concordance',
           conclusion_scope='interpretive triage; discordance does not disprove causality',
           failure_modes='prevalent-state vs risk timescales; reverse causation; pQTL-vs-assay identity'),
      dict(claim_id='corr_topK_zero',
           statement='No primary-endpoint candidate among top-20 model proteins',
           premises='top-20 class-averaged SHAP genes; S3 primary candidates',
           operation='exact-symbol intersection',
           evidence='TableS18b',
           conclusion_scope='model reliance and genetic priority answer different questions',
           failure_modes='top-K cutoff arbitrary; composite/alias mapping gaps'),
      dict(claim_id='corr_coverage',
           statement='27% of BLISS candidates are untestable in the Olink panel',
           premises='S16 exact-symbol mapping; 233 candidates',
           operation='attrition census by status',
           evidence='TableS25b_mapping_attrition',
           conclusion_scope='all plasma-side inferences are conditional on the 170 measurable candidates',
           failure_modes='none - descriptive census'),
  ]
  return pd.DataFrame(rows)


def main():
  s16, s14, s3, pa, enr = load()
  dir_df = direction_concordance(s14, s16, pa)
  att_df = attrition_audit(s16, pa, s3)
  corr_df = correspondence(pa, s16)
  cg_df = claim_graph()

  dir_df.to_csv(OUT / 'direction_concordance.tsv', sep='\t', index=False)
  att_df.to_csv(OUT / 'mapping_attrition.tsv', sep='\t', index=False)
  corr_df.to_csv(OUT / 'correspondence_thresholdfree.tsv', sep='\t', index=False)
  cg_df.to_csv(OUT / 'correspondence_claim_graph.tsv', sep='\t', index=False)

  dir_df.to_csv(SUP / 'TableS25_direction_concordance.tsv', sep='\t', index=False)
  dir_df.to_excel(SUP / 'TableS25_direction_concordance.xlsx', index=False)
  att_df.to_csv(SUP / 'TableS25b_mapping_attrition.tsv', sep='\t', index=False)
  att_df.to_excel(SUP / 'TableS25b_mapping_attrition.xlsx', index=False)
  corr_df.to_csv(SUP / 'TableS26_thresholdfree_correspondence.tsv', sep='\t', index=False)
  corr_df.to_excel(SUP / 'TableS26_thresholdfree_correspondence.xlsx', index=False)
  cg_df.to_csv(SUP / 'TableS26b_correspondence_claim_graph.tsv', sep='\t', index=False)
  cg_df.to_excel(SUP / 'TableS26b_correspondence_claim_graph.xlsx', index=False)

  print(dir_df[['gene','endpoint','plasma_beta','mr_beta_log_OR','class_label']].to_string(index=False))
  print('\nATTRITION:'); print(att_df.to_string(index=False))
  print('\nCORRESPONDENCE:'); print(corr_df.to_string(index=False))
  with open(OUT / 'ukb_bliss_interface_summary.json', 'w') as f:
    json.dump(dict(direction_counts=dir_df.class_label.value_counts().to_dict(),
                   attrition=att_df.to_dict('records'),
                   correspondence=corr_df.to_dict('records'),
                   n_perm=N_PERM, seed=42), f, indent=2, default=str)
  print('\nsaved -> results/v9_sensitivity/ + supplementary S25/S25b/S26/S26b')


if __name__ == '__main__':
  sys.exit(main())

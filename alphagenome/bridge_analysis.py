#!/usr/bin/env python3
"""Bridge analysis: AlphaGenome mechanism layer vs UKB proteome/metabolome/disease.

Three-way concordance for each coloc/MR instrument variant:
  AlphaGenome effect-allele -> predicted gene-expression direction (transcription)
  x cis-pQTL beta             -> effect-allele -> circulating protein level
  x MR beta (TableS35)        -> protein -> disease log-odds
  x plasma beta (TableS31)    -> observed protein-disease association

Sentinel annotation: top (gene, tissue) AlphaGenome hits per priority GWAS lead.

Metabolome bridge: lipid-trait sentinels whose top hit is a lipid-metabolism
gene in liver -> linked to disease-associated NMR fractions (TableS32).

Outputs: results/bridge_concordance.tsv, results/sentinel_annotation.tsv,
         results/metabolome_bridge.tsv
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / 'results'
VAR = HERE / 'variants'
SUP = Path('/home/qiao/biobank/UKB_RAP/integrated_reportv3/manuscript/supplementary')
S31 = SUP / 'TableS31_olink_full_panel_association.tsv'
S32 = SUP / 'TableS32_nmr_full_panel_association.tsv'
S35 = SUP / 'TableS35_coloc_MR_ledger.tsv'
S6D = SUP / 'TableS6d_native_coloc_family.tsv'

CVD_TRACK = ('liver|hepat|heart|cardi|aorta|arter|coronary|adipo|visceral|'
             'monocy|macroph|endothel|smooth muscle|blood|hepg2')
LIPID_EFO = {'EFO_0004530', 'EFO_0004574', 'EFO_0004611', 'EFO_0004612',
             'EFO_0004619', 'EFO_0004610', 'EFO_0003119', 'EFO_0004780'}
LIPID_GENES = {'SORT1', 'CELSR2', 'PSRC1', 'LDLR', 'PCSK9', 'APOE', 'APOC1',
               'APOC2', 'LPA', 'PLG', 'CETP', 'APOA5', 'APOC3', 'APOA1', 'APOB',
               'TRIB1', 'ABCG5', 'ABCG8', 'ANGPTL3', 'ANGPTL4', 'LPL', 'LIPC',
               'LIPG', 'HMGCR', 'NPC1L1', 'TOMM40', 'APOC4'}
NMR_KEYS = 'LDL|VLDL|HDL|remnant|triglycerid|cholesterol|ApoB|ApoA|phospholipid|lipoprotein'

log = logging.getLogger('bridge')
logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')


def swap_set():
    f = RES / 'atlas_ref_swapped.tsv'
    if f.exists():
        return set(pd.read_csv(f, sep='\t', header=None)[0])
    return set()


def load_rna() -> pd.DataFrame:
    p = RES / 'atlas_RNA_SEQ.parquet'
    if not p.exists():
        raise SystemExit('atlas_RNA_SEQ.parquet missing — run atlas-scan first')
    d = pd.read_parquet(p)
    sw = swap_set()
    d['effect_dir_score'] = np.where(d['variant'].isin(sw), -d['score'], d['score'])
    return d


def sign(x):
    try:
        return int(np.sign(float(x)))
    except (TypeError, ValueError):
        return 0


def concordance():
    rna = load_rna()
    iv = pd.read_csv(VAR / 'cis_pqtl_sentinels.tsv', sep='\t')
    iv = iv[iv['source'].str.startswith(('coloc_iv', 'cis_pqtl')) & iv['gene'].notna()]
    mr = pd.read_csv(S35, sep='\t')
    pl = pd.read_csv(S31, sep='\t')
    t6 = pd.read_csv(S6D, sep='\t')
    passers = t6[t6.iloc[:, -1] == True][['gene', 'endpoint']]  # noqa: E712
    rows = []
    for _, v in iv.iterrows():
        gene = v['gene']
        hits = rna[rna['variant'] == v['variant_id']]
        tgt = hits[hits['gene_name'] == gene].copy()
        tgt['abs'] = tgt['effect_dir_score'].abs()
        cvd = tgt[tgt['biosample_name'].str.contains(CVD_TRACK, case=False, na=False)]
        best_cvd = cvd.loc[cvd['abs'].idxmax()] if len(cvd) else None
        best_any = tgt.loc[tgt['abs'].idxmax()] if len(tgt) else None
        pqtl_s = sign(v['beta'])
        endpoints = passers[passers['gene'] == gene]['endpoint'].tolist() or \
            [v['efo_id']]
        for ep in endpoints:
            ep_key = 'HF' if 'HF' in str(ep) else 'MI'
            m = mr[(mr['gene'] == gene) & (mr['endpoint'] == ep)]
            p_ = pl[(pl['gene'] == gene) & (pl['endpoint'] == ep_key)]
            ag_s = sign(best_cvd['effect_dir_score']) if best_cvd is not None else 0
            mr_s = sign(m['beta_log_OR_per_protein_unit'].iloc[0]) if len(m) else 0
            pl_s = sign(p_['beta'].iloc[0]) if len(p_) else 0
            if best_cvd is None or abs(best_cvd['effect_dir_score']) < 0.15:
                verdict = 'no_gene_hit'
            elif ag_s == pqtl_s:
                verdict = 'transcription_consistent'
            else:
                verdict = 'post_transcriptional_likely'
            if v['rsid'] == 'rs11591147':
                verdict += '+coding_caveat'
            rows.append(dict(
                gene=gene, endpoint=ep, rsid=v['rsid'], variant=v['variant_id'],
                source=v['source'], pqtl_beta=v['beta'],
                ag_gene=gene,
                ag_tissue=best_cvd['biosample_name'] if best_cvd is not None else '',
                ag_score=best_cvd['effect_dir_score'] if best_cvd is not None else np.nan,
                ag_best_any_tissue=best_any['biosample_name'] if best_any is not None else '',
                ag_best_any_score=best_any['effect_dir_score'] if best_any is not None else np.nan,
                ag_sign=ag_s, pqtl_sign=pqtl_s,
                mr_beta=m['beta_log_OR_per_protein_unit'].iloc[0] if len(m) else np.nan,
                mr_q=m['MR_q_BH'].iloc[0] if len(m) else np.nan, mr_sign=mr_s,
                plasma_beta=p_['beta'].iloc[0] if len(p_) else np.nan,
                plasma_fdr=p_['fdr'].iloc[0] if len(p_) else np.nan, plasma_sign=pl_s,
                chain_verdict=verdict))
    out = pd.DataFrame(rows)
    out.to_csv(RES / 'bridge_concordance.tsv', sep='\t', index=False)
    log.info('concordance: %d rows, verdicts:\n%s', len(out),
             out['chain_verdict'].value_counts().to_string())
    return out


def sentinel_annotation(top_k=3):
    rna = load_rna()
    g = pd.read_csv(VAR / 'gwas_sentinels.tsv', sep='\t')
    rows = []
    for _, v in g[g['priority']].iterrows():
        hits = rna[rna['variant'] == v['variant_id']].copy()
        hits['abs'] = hits['effect_dir_score'].abs()
        hits = hits.sort_values('abs', ascending=False).head(top_k)
        for rank, (_, h) in enumerate(hits.iterrows(), 1):
            rows.append(dict(rsid=v['rsid'], variant=v['variant_id'],
                             efo_id=v['efo_id'], rank=rank, gene=h['gene_name'],
                             tissue=h['biosample_name'], score=h['effect_dir_score']))
    out = pd.DataFrame(rows)
    out.to_csv(RES / 'sentinel_annotation.tsv', sep='\t', index=False)
    log.info('sentinel_annotation: %d rows', len(out))
    return out


def metabolome_bridge():
    rna = load_rna()
    g = pd.read_csv(VAR / 'gwas_sentinels.tsv', sep='\t')
    g = g[g['efo_id'].isin(LIPID_EFO) | g['priority']]
    nmr = pd.read_csv(S32, sep='\t')
    nmr_sig = nmr[(nmr['fdr'] < 0.05) &
                  nmr['name'].str.contains(NMR_KEYS, case=False, na=False)]
    rows = []
    for _, v in g.iterrows():
        hits = rna[rna['variant'] == v['variant_id']].copy()
        hits['abs'] = hits['effect_dir_score'].abs()
        liver = hits[hits['biosample_name'].str.contains('liver|hepg2', case=False, na=False)]
        top = liver.loc[liver['abs'].idxmax()] if len(liver) else None
        if top is None or top['gene_name'] not in LIPID_GENES or top['abs'] < 0.15:
            continue
        for _, m in nmr_sig.iterrows():
            rows.append(dict(rsid=v['rsid'], variant=v['variant_id'],
                             efo_id=v['efo_id'], ag_gene=top['gene_name'],
                             liver_score=top['effect_dir_score'],
                             nmr_fraction=m['name'], nmr_beta=m['beta'],
                             nmr_fdr=m['fdr'], endpoint=m['endpoint']))
    out = pd.DataFrame(rows)
    out.to_csv(RES / 'metabolome_bridge.tsv', sep='\t', index=False)
    log.info('metabolome_bridge: %d rows over %d variants',
             len(out), out['variant'].nunique() if len(out) else 0)
    return out


if __name__ == '__main__':
    concordance()
    sentinel_annotation()
    metabolome_bridge()

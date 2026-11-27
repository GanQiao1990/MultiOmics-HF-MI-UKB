#!/usr/bin/env python3
"""V9 sensitivity: formalized genetic evidence layering + druggability table.

Counts, per gene, how many independent evidence layers support it:
  1. BLISS PWAS endpoint candidate (Table S3)
  2. Coloc grid+permutation pass (Table S6d)
  3. Strong-instrument MR with BH q<0.05 (Table S15b)
  4. Open Targets recorded cardiovascular association (Table S19)

Adds Pharos target-development level (Tclin/Tchem/Tbio/Tdark) for druggability.
Descriptive evidence census only; not a new multiplicity family.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SI = ROOT / 'manuscript/supplementary'
OUT = ROOT / 'results/v9_sensitivity'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cand = pd.read_csv(SI / 'TableS3_hfmi_endpoint_candidates.tsv', sep='\t', low_memory=False)
    coloc = pd.read_csv(SI / 'TableS6d_native_coloc_family.tsv', sep='\t', low_memory=False)
    mr = pd.read_csv(SI / 'TableS15b_native_strong_MR.tsv', sep='\t', low_memory=False)
    ann = pd.read_csv(SI / 'TableS19_hfmi233_external_annotation_census.tsv', sep='\t', low_memory=False)

    genes = sorted(set(cand.protein) | set(coloc.gene) | set(mr.gene) | set(ann.gene.dropna()))
    t = pd.DataFrame({'gene': genes})

    c = cand.groupby('protein').agg(
        bliss_endpoints=('endpoint', lambda s: '|'.join(sorted(set(s)))),
        bliss_lomo_robust_endpoints=('lomo_robust', lambda s: ''),
        min_fdr_acat=('fdr_acat', 'min'),
        min_p_acat=('p_acat', 'min'))
    c['bliss_lomo_robust_endpoints'] = cand.loc[cand.lomo_robust == True].groupby('protein')['endpoint'].agg(lambda s: '|'.join(sorted(set(s))))
    t = t.merge(c, left_on='gene', right_index=True, how='left')
    t['bliss_candidate'] = t.bliss_endpoints.notna()

    co = coloc.groupby('gene').agg(
        coloc_pass_endpoints=('endpoint', lambda s: '|'.join(sorted(set(s[coloc.loc[s.index, 'grid_and_perm_pass'] == True])))),
        coloc_min_pp_h4=('min_pp_h4', 'max'),
        coloc_min_perm_q=('perm_q_grid', 'min'))
    t = t.merge(co, left_on='gene', right_index=True, how='left')
    t['coloc_grid_perm_pass'] = t.coloc_pass_endpoints.fillna('') != ''

    m = mr.groupby('gene').agg(
        mr_endpoints=('endpoint', lambda s: '|'.join(sorted(set(s)))),
        mr_min_q=('MR_q_BH', 'min'),
        mr_methods=('method', lambda s: '|'.join(sorted(set(s.dropna())))),
        mr_directions=('direction_status', lambda s: '|'.join(sorted(set(s.dropna())))),
        mr_max_n_IV=('n_IV', 'max'),
        mr_min_F=('min_F', 'min'))
    t = t.merge(m, left_on='gene', right_index=True, how='left')
    t['mr_q_lt_0.05'] = t['mr_min_q'].lt(0.05).fillna(False)

    a = ann[['gene', 'gene_name', 'pharos_tdl', 'ot_cvd_hits', 'ot_cvd_top', 'ot_tractability', 'gnomad_pLI']].drop_duplicates('gene')
    t = t.merge(a, on='gene', how='left')
    t['ot_cvd_known'] = t.ot_cvd_hits.fillna(0).astype(float).gt(0)

    t['n_evidence_layers'] = (t.bliss_candidate.astype(int) + t.coloc_grid_perm_pass.astype(int)
                              + t['mr_q_lt_0.05'].astype(int) + t.ot_cvd_known.astype(int))
    t['genetic_layers'] = (t.bliss_candidate.astype(int) + t.coloc_grid_perm_pass.astype(int)
                           + t['mr_q_lt_0.05'].astype(int))
    t = t.sort_values(['genetic_layers', 'n_evidence_layers', 'min_p_acat'],
                      ascending=[False, False, True]).reset_index(drop=True)
    t.to_csv(OUT / 'Table_genetic_evidence_tiers.tsv', sep='\t', index=False)

    summary = dict(
        n_genes=int(len(t)),
        layer_distribution={int(k): int(v) for k, v in t.genetic_layers.value_counts().sort_index().items()},
        all_four_layers=t.loc[t.n_evidence_layers == 4, 'gene'].tolist(),
        three_genetic_layers=t.loc[t.genetic_layers == 3, 'gene'].tolist(),
        pharos_tclin=t.loc[t.pharos_tdl.eq('Tclin'), 'gene'].tolist(),
        pharos_tchem=int(t.pharos_tdl.eq('Tchem').sum()),
        pharos_tbio=int(t.pharos_tdl.eq('Tbio').sum()),
        note='layers: BLISS candidate | coloc grid+perm pass | MR BH q<0.05 | OT CVD known; descriptive census')
    (OUT / 'genetic_tier_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'note'}, indent=2)[:3000])


if __name__ == '__main__':
    main()

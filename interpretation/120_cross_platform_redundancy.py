#!/usr/bin/env python3
"""Cross-platform redundancy localization: does the NMR increment revive when
proteins that absorb it are removed?

Reviewer direction 2. Two complementary probes, both on the primary cohort,
split, parameters and bootstrap protocol (script 114 machinery):

(a) Correlation-guided protein removal. Proteins whose training Spearman
    correlation with ANY absolute NMR field reaches a threshold (0.5 primary,
    0.7 sensitivity) are removed from the Olink block; the NMR-over-Olink
    increment is then re-estimated in the reduced space. If the increment
    revives, the redundancy is localized to the removed set.

(b) Residual method. Each absolute NMR field is regressed (ridge) on the
    full Olink block within the training partition; the NMR residuals are
    appended to clinical+Olink. A non-zero increment of the residual block
    localizes metabolite information that the protein panel cannot absorb.

Usage:
  python3 scripts/120_cross_platform_redundancy.py refit
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "inc114", ROOT / "scripts/114_incident_only_refit.py")
inc = importlib.util.module_from_spec(_spec)
sys.modules["inc114"] = inc
_spec.loader.exec_module(inc)

OUT = ROOT / 'results/v9_sensitivity'
NAMED = ['APOB', 'APOE', 'PCSK9', 'LPA', 'APOC1', 'APOC2', 'APOC3', 'APOA1',
         'APOA2', 'CETP', 'PLTP', 'LIPC', 'LPL', 'SORT1', 'CDH13']


def main():
    frame, names = inc.load_frames('sampled')
    nmr_names = json.loads(inc.MANIFEST.read_text())['fields']
    nmr_fields = [f for f in names if f in nmr_names]
    abs_fields = [f for f in nmr_fields
                  if 'percentage' not in nmr_names[f].lower()
                  and not __import__('re').search(r'\bratio\b', nmr_names[f].lower())]
    prot_fields = [f for f in names if f not in nmr_fields
                   and f not in inc.CLINICAL]

    X = frame[names].apply(pd.to_numeric, errors='coerce').to_numpy(np.float32)
    y = frame['class'].to_numpy(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y,
                                          random_state=inc.SEED)
    nmr = set(nmr_names)
    idx = {f: i for i, f in enumerate(names)}

    # (a) training Spearman: protein x absolute-NMR (rank-transform + matmul;
    # full pandas .corr would compute the unneeded 3,093 x 3,093 matrix).
    # NaN ranks are filled with the column-median rank (equivalent to median
    # imputation before ranking) so the cross-block matrix is complete.
    tr_df = pd.DataFrame(Xtr[:, [idx[f] for f in prot_fields + abs_fields]],
                         columns=prot_fields + abs_fields)
    ranks = tr_df.rank().fillna(tr_df.rank().median()).to_numpy()
    n = len(ranks)
    rp = ranks[:, :len(prot_fields)] - ranks[:, :len(prot_fields)].mean(0)
    rn = ranks[:, len(prot_fields):] - ranks[:, len(prot_fields):].mean(0)
    corr = (rp.T @ rn) / n
    sd_p = rp.std(0, ddof=0); sd_n = rn.std(0, ddof=0)
    corr = np.abs(corr / np.outer(sd_p, sd_n))
    corr = pd.DataFrame(corr, index=prot_fields, columns=abs_fields)
    max_corr = corr.max(axis=1)

    removal_sets = {}
    for thr in (0.5, 0.7):
        removed = sorted(max_corr[max_corr >= thr].index)
        removal_sets[str(thr)] = removed
        named_hits = [p for p in NAMED
                      if p.lower() in {r.lower() for r in removed}]
        print(f'threshold {thr}: removing {len(removed)} proteins; '
              f'named hits: {named_hits}', flush=True)

    def fit_spec(sel_names):
        msk = np.array([f in sel_names or f in inc.CLINICAL for f in names])
        tr, te, keep = inc.prep(Xtr, Xte, msk)
        m = LGBMClassifier(random_state=inc.SEED, n_jobs=16, verbose=-1,
                           class_weight='balanced', **inc.PARAMS)
        m.fit(tr, ytr)
        return m.predict_proba(te)

    probas = {
        'clinical_olink': fit_spec(set(prot_fields)),
        'combined': fit_spec(set(prot_fields) | set(nmr_fields)),
        'clinical_olink_rm05': fit_spec(set(prot_fields) - set(removal_sets['0.5'])),
        'combined_rm05': fit_spec((set(prot_fields) - set(removal_sets['0.5']))
                                  | set(nmr_fields)),
        'clinical_olink_rm07': fit_spec(set(prot_fields) - set(removal_sets['0.7'])),
        'combined_rm07': fit_spec((set(prot_fields) - set(removal_sets['0.7']))
                                  | set(nmr_fields)),
    }

    # (b) residual method: ridge NMR-abs ~ Olink on median-imputed,
    # standardized training rows
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    imp_p = SimpleImputer(strategy='median').fit(
        Xtr[:, [idx[f] for f in prot_fields]])
    imp_n = SimpleImputer(strategy='median').fit(
        Xtr[:, [idx[f] for f in abs_fields]])
    sc_p, sc_n = StandardScaler(), StandardScaler()
    Ptr = sc_p.fit_transform(imp_p.transform(Xtr[:, [idx[f] for f in prot_fields]]))
    Pte = sc_p.transform(imp_p.transform(Xte[:, [idx[f] for f in prot_fields]]))
    Ntr = sc_n.fit_transform(imp_n.transform(Xtr[:, [idx[f] for f in abs_fields]]))
    Nte = sc_n.transform(imp_n.transform(Xte[:, [idx[f] for f in abs_fields]]))
    ridge = Ridge(alpha=10.0).fit(Ptr, Ntr)
    resid_te = Nte - ridge.predict(Pte)
    resid_tr = Ntr - ridge.predict(Ptr)

    def fit_with_resid(use_resid):
        base_cols = [idx[f] for f in prot_fields]
        Xtr2 = np.hstack([Xtr[:, base_cols],
                          resid_tr if use_resid else Ntr])
        Xte2 = np.hstack([Xte[:, base_cols],
                          resid_te if use_resid else Nte])
        keep = np.flatnonzero(np.isnan(Xtr2).mean(0) <= .5)
        from sklearn.impute import SimpleImputer
        imp = SimpleImputer(strategy='median').fit(Xtr2[:, keep])
        m = LGBMClassifier(random_state=inc.SEED, n_jobs=16, verbose=-1,
                           class_weight='balanced', **inc.PARAMS)
        m.fit(imp.transform(Xtr2[:, keep]), ytr)
        return m.predict_proba(imp.transform(Xte2[:, keep]))

    probas['clinical_olink_nmrresid'] = fit_with_resid(True)
    probas['clinical_olink_nmrabs'] = fit_with_resid(False)

    order = list(probas)
    aucs = inc.paired_boot(yte, [probas[s] for s in order])
    np.savez_compressed(OUT / 'cross_platform_redundancy_aucs.npz',
                        aucs=aucs, order=np.array(order))
    np.savez_compressed(OUT / 'cross_platform_redundancy_probas.npz', **probas)
    d = pd.DataFrame(aucs, columns=order)
    incr = {k: inc.tost(v) for k, v in dict(
        nmr_given_olink_primary=d.combined - d.clinical_olink,
        nmr_given_olink_rm05=d.combined_rm05 - d.clinical_olink_rm05,
        nmr_given_olink_rm07=d.combined_rm07 - d.clinical_olink_rm07,
        nmrresid_given_olink=d.clinical_olink_nmrresid - d.clinical_olink,
        nmrabs_given_olink_unadj=d.clinical_olink_nmrabs - d.clinical_olink,
    ).items()}

    named_removed = {k: [p for p in NAMED
                         if p.lower() in {r.lower() for r in v}]
                     for k, v in removal_sets.items()}
    out = dict(
        design='Redundancy localization: (a) remove proteins with training '
               'Spearman >= thr vs any absolute NMR field, refit, re-estimate '
               'NMR-over-Olink; (b) ridge residuals of absolute NMR on the '
               'Olink block appended to clinical+Olink. Same split/params/'
               '2,000 paired bootstraps as primary.',
        removal_counts={k: len(v) for k, v in removal_sets.items()},
        named_proteins_removed=named_removed,
        removal_sets=removal_sets,
        increments=incr, params=inc.PARAMS)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'cross_platform_redundancy.json').write_text(
        json.dumps(out, indent=2, default=str) + '\n')
    rows = [dict(increment=k, point=v['point'], ci90_lo=v['ci90'][0],
                 ci90_hi=v['ci90'][1],
                 equiv_0p005=v['equivalence']['0.005'],
                 equiv_0p01=v['equivalence']['0.01'],
                 equiv_0p02=v['equivalence']['0.02'])
            for k, v in incr.items()]
    pd.DataFrame(rows).to_csv(OUT / 'TableS22g_redundancy_localization.tsv',
                              sep='\t', index=False)
    print(json.dumps({k: dict(point=round(v['point'], 5),
                              ci90=[round(x, 5) for x in v['ci90']],
                              eq01=v['equivalence']['0.01'])
                      for k, v in incr.items()}, indent=2))


if __name__ == '__main__':
    main()

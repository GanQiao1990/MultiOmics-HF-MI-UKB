#!/usr/bin/env python3
"""NMR block decomposition: absolute vs derived fields, module-level increments.

Reviewer direction 1: (a) re-test the NMR-over-Olink increment using only the
absolute-quantification NMR fields (the 251-field block contains ~81
percentage/ratio fields derived from other same-panel measures and is
internally collinear); (b) module-level grouped importance (VLDL/IDL/LDL/HDL
subclasses, fatty acids, amino acids, glycolysis, ketones, inflammation, ...)
via module-only increments over clinical+Olink and module-level joint
permutation within the full model.

All fits reuse the primary cohort, split, parameters and bootstrap protocol
(script 114 machinery). No new data needed.

Usage:
  python3 scripts/119_nmr_block_decomposition.py refit
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "inc114", ROOT / "scripts/114_incident_only_refit.py")
inc = importlib.util.module_from_spec(_spec)
sys.modules["inc114"] = inc
_spec.loader.exec_module(inc)

OUT = ROOT / 'results/v9_sensitivity'
STAB = ROOT / 'results/v8_revision_2026-09-29/primary_shap_stability.tsv'

AA = {'alanine', 'glutamine', 'glycine', 'histidine', 'isoleucine', 'leucine',
      'valine', 'phenylalanine', 'tyrosine'}
GLY = {'glucose', 'lactate', 'pyruvate', 'citrate', 'glucose-lactate'}
KET = {'3-hydroxybutyrate', 'acetoacetate', 'acetone'}
WSPL = {'phosphatidylcholines', 'phosphoglycerides', 'sphingomyelins',
        'total cholines'}


def classify(name):
    n = name.lower()
    if 'remnant' in n:
        return 'Remnant cholesterol'
    if 'idl' in n:
        return 'IDL'
    if 'vldl' in n or 'chylomicron' in n:
        return 'VLDL/Chylomicrons'
    if 'ldl' in n:
        return 'LDL'
    if 'hdl' in n:
        return 'HDL'
    if 'apolipoprotein' in n:
        return 'Apolipoproteins'
    if 'fatty acid' in n or 'unsaturation' in n:
        return 'Fatty acids'
    if any(w in n for w in AA):
        return 'Amino acids'
    if any(w in n for w in GLY):
        return 'Glycolysis-related'
    if any(w in n for w in KET):
        return 'Ketones'
    if 'glycoprotein acetyl' in n:
        return 'Inflammation (GlycA)'
    if any(w in n for w in WSPL):
        return 'Whole-serum phospholipids'
    if 'average diameter' in n:
        return 'Particle size'
    if ('total' in n and ('cholesterol' in n or 'triglyceride' in n
                          or 'lipid' in n or 'lipoprotein' in n)):
        return 'Global lipid sums'
    return 'Other (albumin/creatinine/acetate)'


def is_derived(name):
    n = name.lower()
    # word-boundary 'ratio': 'concentration' contains the substring 'ratio'
    return 'percentage' in n or bool(__import__('re').search(r'\bratio\b', n))


MODULE_ORDER = ['VLDL/Chylomicrons', 'IDL', 'LDL', 'HDL', 'Remnant cholesterol',
                'Apolipoproteins', 'Fatty acids', 'Amino acids',
                'Glycolysis-related', 'Ketones', 'Inflammation (GlycA)',
                'Whole-serum phospholipids',
                'Global lipid sums', 'Other (albumin/creatinine/acetate)']


def main():
    frame, names = inc.load_frames('sampled')
    manifest = inc.MANIFEST
    nmr_names = {k: v for k, v in
                 json.loads(manifest.read_text())['fields'].items()}
    modules = {f: classify(v) for f, v in nmr_names.items()}
    derived = {f: is_derived(v) for f, v in nmr_names.items()}
    nmr_fields = [f for f in names if f in nmr_names]
    abs_fields = [f for f in nmr_fields if not derived[f]]
    der_fields = [f for f in nmr_fields if derived[f]]
    print(f'NMR fields {len(nmr_fields)}: absolute {len(abs_fields)}, '
          f'derived {len(der_fields)}', flush=True)
    mod_counts = pd.Series([modules[f] for f in nmr_fields]).value_counts()
    print(mod_counts.to_string(), flush=True)

    X = frame[names].apply(pd.to_numeric, errors='coerce').to_numpy(np.float32)
    y = frame['class'].to_numpy(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y,
                                          random_state=inc.SEED)
    nmr = set(nmr_names)

    def mask(spec):
        if spec == 'clinical':
            sel = [f in inc.CLINICAL for f in names]
        elif spec == 'clinical_olink':
            sel = [f in inc.CLINICAL or (f not in nmr and f not in inc.CLINICAL)
                   for f in names]
        elif spec == 'nmr_full':
            sel = [f in inc.CLINICAL or f in nmr for f in names]
        elif spec == 'nmr_abs':
            sel = [f in inc.CLINICAL or f in abs_fields for f in names]
        elif spec == 'nmr_derived':
            sel = [f in inc.CLINICAL or f in der_fields for f in names]
        elif spec == 'combined':
            sel = [f in inc.CLINICAL or f in nmr
                   or (f not in nmr and f not in inc.CLINICAL) for f in names]
        elif spec == 'clinical_olink_nmr_abs':
            sel = [f in inc.CLINICAL or f in abs_fields
                   or (f not in nmr and f not in inc.CLINICAL) for f in names]
        elif spec == 'clinical_olink_nmr_derived':
            sel = [f in inc.CLINICAL or f in der_fields
                   or (f not in nmr and f not in inc.CLINICAL) for f in names]
        else:  # clinical_olink_<module>
            mod = spec.replace('clinical_olink_', '')
            sel = [f in inc.CLINICAL
                   or (f not in nmr and f not in inc.CLINICAL)
                   or modules.get(f) == mod for f in names]
        return np.array(sel, dtype=bool)

    base = ['clinical', 'clinical_olink', 'nmr_abs', 'nmr_derived', 'nmr_full',
            'combined', 'clinical_olink_nmr_abs', 'clinical_olink_nmr_derived']
    mod_specs = [f'clinical_olink_{m}' for m in MODULE_ORDER]
    probas, res = {}, {}
    for spec in base + mod_specs:
        tr, te, keep = inc.prep(Xtr, Xte, mask(spec))
        m = LGBMClassifier(random_state=inc.SEED, n_jobs=16, verbose=-1,
                           class_weight='balanced', **inc.PARAMS)
        m.fit(tr, ytr)
        p = m.predict_proba(te)
        probas[spec] = p
        res[spec] = inc.metrics(yte, p) | {'n_features': int(len(keep))}
        print(spec, round(res[spec]['auc_macro_ovr'], 5), flush=True)

    order = base + mod_specs
    aucs = inc.paired_boot(yte, [probas[s] for s in order])
    np.savez_compressed(OUT / 'nmr_block_decomposition_aucs.npz',
                        aucs=aucs, order=np.array(order))
    np.savez_compressed(OUT / 'nmr_block_decomposition_probas.npz', **probas)
    d = pd.DataFrame(aucs, columns=order)
    incr = {k: inc.tost(v) for k, v in dict(
        nmr_full_given_olink=d.combined - d.clinical_olink,
        nmr_abs_given_olink=d.clinical_olink_nmr_abs - d.clinical_olink,
        nmr_derived_given_olink=d.clinical_olink_nmr_derived - d.clinical_olink,
        **{f'{s.replace("clinical_olink_", "")}_only_given_olink':
           d[s] - d.clinical_olink for s in mod_specs}).items()}

    # Module-level joint permutation within the full model (300 permutations).
    # The full model is fitted ONCE; each permutation only permutes test columns
    # and re-scores, matching the block-permutation protocol of Table S22b.
    from sklearn.impute import SimpleImputer
    keep_all = np.ones(len(names), dtype=bool)
    sub_tr, sub_te, keep = inc.prep(Xtr, Xte, keep_all)
    imp = SimpleImputer(strategy='median').fit(Xtr[:, keep])
    m_full = LGBMClassifier(random_state=inc.SEED, n_jobs=16, verbose=-1,
                            class_weight='balanced', **inc.PARAMS)
    m_full.fit(sub_tr, ytr)
    base_auc = inc.metrics(yte, m_full.predict_proba(sub_te))['auc_macro_ovr']
    rng = np.random.default_rng(420000)
    perm = {}
    for mod in MODULE_ORDER + ['ALL_NMR']:
        cols = [names.index(f) for f in nmr_fields
                if mod == 'ALL_NMR' or modules[f] == mod]
        if not cols:
            continue
        losses = []
        for _ in range(300):
            Xp = Xte.copy()
            # joint block permutation: one row permutation applied to every
            # column of the module, preserving within-block structure
            # (protocol of Table S22b)
            rows = rng.permutation(len(Xp))
            Xp[:, cols] = Xp[rows][:, cols]
            loss = base_auc - inc.metrics(
                yte, m_full.predict_proba(imp.transform(Xp[:, keep])))['auc_macro_ovr']
            losses.append(loss)
        perm[mod] = dict(median_loss=float(np.median(losses)),
                         q25=float(np.quantile(losses, .25)),
                         q75=float(np.quantile(losses, .75)))
        print('perm', mod, round(perm[mod]['median_loss'], 5), flush=True)

    # Module SHAP shares from the primary fit
    stab = pd.read_csv(STAB, sep='\t').set_index('feature')
    nmr_stab = stab.loc[[f for f in nmr_fields if f in stab.index]]
    shares = (nmr_stab.assign(module=[modules[f] for f in nmr_stab.index])
              .groupby('module')['mean_abs_shap'].sum()
              .sort_values(ascending=False))
    total_nmr = float(shares.sum())
    total_all = float(stab['mean_abs_shap'].sum())

    out = dict(design='NMR block decomposition; absolute vs derived split and '
                      'module-only increments over clinical+Olink; module joint '
                      'permutation (300) within the full model; 2,000 paired '
                      'bootstraps; inherited parameters',
               n_absolute=len(abs_fields), n_derived=len(der_fields),
               module_counts=mod_counts.to_dict(),
               spec_metrics=res, increments=incr, permutation_losses=perm,
               module_shap_share_of_nmr={k: float(v / total_nmr)
                                         for k, v in shares.items()},
               nmr_share_of_total_shap=float(total_nmr / total_all),
               params=inc.PARAMS)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'nmr_block_decomposition.json').write_text(json.dumps(out, indent=2) + '\n')

    rows = [dict(increment=k, point=v['point'], ci90_lo=v['ci90'][0],
                 ci90_hi=v['ci90'][1],
                 equiv_0p005=v['equivalence']['0.005'],
                 equiv_0p01=v['equivalence']['0.01'],
                 equiv_0p02=v['equivalence']['0.02'])
            for k, v in incr.items()]
    pd.DataFrame(rows).to_csv(OUT / 'TableS22e_nmr_decomposition_increments.tsv',
                              sep='\t', index=False)
    perm_rows = [dict(module=k, median_auc_loss=v['median_loss'],
                      q25=v['q25'], q75=v['q75'],
                      shap_share_of_nmr=out['module_shap_share_of_nmr'].get(k))
                 for k, v in perm.items()]
    pd.DataFrame(perm_rows).to_csv(OUT / 'TableS22f_nmr_module_permutation.tsv',
                                   sep='\t', index=False)
    print(json.dumps({k: dict(point=round(v['point'], 5),
                              ci90=[round(x, 5) for x in v['ci90']],
                              eq01=v['equivalence']['0.01'])
                      for k, v in incr.items()}, indent=2))


if __name__ == '__main__':
    main()

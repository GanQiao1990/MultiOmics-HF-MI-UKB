#!/usr/bin/env python3
"""Incident-only / prevalent-only sensitivity refit of the primary four-class model.

Prepared 2026-10-04 for the mid-October UKB data window. Needs:
  exports/incident_cvd/first_occurrence_dates.csv          (dx extract_dataset; see NEXT_COMMANDS.txt)
  results/incident_cvd_dates/merged_first_occurrence.csv   (script 69 output)

Design fixed in advance (mirrors the primary analysis):
- Classes: control / HF-only / MI-only / HF+MI from eid lists (identical to script 74/107).
- Strata: 'incident' = all class-defining first-occurrence dates after p53_i0 sampling;
  'prevalent' = all before; mixed-direction or missing-date cases are excluded from both
  and counted in the JSON.
- Controls: exact primary seed-42 sample of 5,000 (same pandas call as script 74), so the
  refit is comparable with the primary Table S20/S22 rows; --controls all uses the full
  control set (script-108 style).
- Features: identical selection rule (manifest-filtered NMR + Olink + 3 covariates);
  missingness <=50% filter and median imputation fitted on the stratum training split only.
- Inherited LightGBM parameters (results/ml_13models_shap/leakage_free_metrics.json).
- Split: stratified seed-42 80/20 within the stratum.
- Increments: 2,000 paired class-stratified test bootstraps (seed 430030), ci90 +
  two one-sided tests against a +/-0.01 macro-AUC margin.

Usage:
  python3 114_incident_only_refit.py check
  python3 114_incident_only_refit.py refit --stratum incident
  python3 114_incident_only_refit.py refit --stratum prevalent
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parents[1] / 'UKB_RAP'
CASES_PATH = BASE / 'exports/table_exporter/nmr_olink_hfmi_cases.csv'
CONTROLS_PATH = BASE / 'exports/table_exporter/nmr_olink_controls.csv'
PHENO_PATH = BASE / 'exports/hf_mi_pheno_min/phenotypes.csv'
EID_DIR = BASE / 'exports/hf_mi_pheno_min/eid_lists'
TIMING_PATH = ROOT / 'results/incident_cvd_dates/merged_first_occurrence.csv'
MANIFEST = ROOT / 'results/v8_revision_2026-09-29/nmr_assay_manifest.json'
PARAMS = json.loads((ROOT / 'results/ml_13models_shap/leakage_free_metrics.json').read_text())['taskA_4class']['params']
OUT = ROOT / 'results/v9_sensitivity'
CLINICAL = ['sex', 'age', 'bmi']
SPECS = ['clinical', 'clinical_olink', 'clinical_nmr', 'combined']
SEED = 42
BOOT_SEED = 430030


def load_eid_sets():
    def _load(p):
        return set(open(p).read().strip().split('\n'))
    return (_load(EID_DIR / 'hf_cases.eid.txt'),
            _load(EID_DIR / 'mi_cases.eid.txt'),
            _load(EID_DIR / 'controls_no_hf_mi.eid.txt'))


def norm_eid(s):
    return s.astype(str).str.replace(r'\.0$', '', regex=True)


def load_frames(controls_mode):
    hf_set, mi_set, ctrl_set = load_eid_sets()
    directory = BASE / 'exports/table_exporter'
    assay = pd.read_csv(directory / 'olink_instance_0_full.csv', nrows=0).columns.tolist()[1:]
    header = pd.read_csv(CASES_PATH, nrows=0).columns.tolist()
    nmr_all = [c for c in header if re.fullmatch(r'p\d+_i0', c)]
    manifest = set(json.loads(MANIFEST.read_text())['fields'])
    # Assay-manifest rule (script 95/108), NOT the retired prefix rule: keep non-p*_i0 fields
    # plus manifest-verified NMR fields.
    names = CLINICAL + nmr_all + [c for c in assay if c in header]
    names = [f for f in names if not re.fullmatch(r'p\d+_i0', f) or f in manifest]
    use = ['eid'] + names[3:]

    df_cases = pd.read_csv(CASES_PATH, usecols=use, low_memory=False)
    ctrl_eids = pd.read_csv(CONTROLS_PATH, usecols=['eid'], low_memory=False)
    if controls_mode == 'sampled':
        idx = ctrl_eids.sample(n=5000, random_state=SEED).index
        df_ctrls = pd.read_csv(CONTROLS_PATH, usecols=use, low_memory=False,
                               skiprows=lambda i: i not in set([0] + list(idx + 1)))
    else:
        df_ctrls = pd.read_csv(CONTROLS_PATH, usecols=use, low_memory=False)

    df_cases['eid'] = norm_eid(df_cases['eid'])
    df_ctrls['eid'] = norm_eid(df_ctrls['eid'])
    pheno = pd.read_csv(PHENO_PATH, low_memory=False).rename(
        columns={'participant.eid': 'eid', 'participant.p31': 'sex',
                 'participant.p21022': 'age', 'participant.p21001_i0': 'bmi'})
    pheno = pheno[['eid', 'sex', 'age', 'bmi']]
    pheno['eid'] = norm_eid(pheno['eid'])
    df_cases = df_cases.merge(pheno, on='eid', how='left')
    df_ctrls = df_ctrls.merge(pheno, on='eid', how='left')

    def cls(e):
        e = str(e)
        return 3 if e in hf_set and e in mi_set else 1 if e in hf_set else 2 if e in mi_set else -1

    df_cases['class'] = df_cases.eid.map(cls)
    df_cases = df_cases.loc[df_cases['class'].ge(0)].copy()
    df_ctrls['class'] = 0
    frame = pd.concat([df_cases, df_ctrls], ignore_index=True)
    frame['eid'] = norm_eid(frame['eid'])
    return frame, names


def stratum_mask(frame, mode):
    cls, hf_t, mi_t = frame['class'], frame['hf_timing'], frame['mi_timing']
    m = pd.Series(True, index=frame.index)
    if mode == 'incident':
        m[cls == 1] = hf_t.eq('incident')
        m[cls == 2] = mi_t.eq('incident')
        m[cls == 3] = hf_t.eq('incident') & mi_t.eq('incident')
    else:
        m[cls == 1] = hf_t.eq('prevalent')
        m[cls == 2] = mi_t.eq('prevalent')
        m[cls == 3] = hf_t.eq('prevalent') & mi_t.eq('prevalent')
    return m


def prep(Xtr, Xte, mask):
    Xtr2, Xte2 = Xtr[:, mask], Xte[:, mask]
    keep = np.flatnonzero(np.isnan(Xtr2).mean(axis=0) <= .5)
    imp = SimpleImputer(strategy='median').fit(Xtr2[:, keep])
    return imp.transform(Xtr2[:, keep]), imp.transform(Xte2[:, keep]), keep


def metrics(y, proba):
    pred = proba.argmax(axis=1)
    return dict(auc_macro_ovr=float(roc_auc_score(y, proba, multi_class='ovr', average='macro')),
                f1_macro=float(f1_score(y, pred, average='macro')),
                balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                confusion_matrix=confusion_matrix(y, pred).tolist())


def tost(diffs, margins=(0.005, 0.01, 0.02)):
    lo90, hi90 = np.quantile(diffs, [0.05, 0.95])
    lo95, hi95 = np.quantile(diffs, [0.025, 0.975])
    return dict(point=float(diffs.mean()), ci95=[float(lo95), float(hi95)],
                ci90=[float(lo90), float(hi90)],
                equivalence={str(d): bool(lo90 > -d and hi90 < d) for d in margins})


def paired_boot(y, probas, B=2000, seed=BOOT_SEED):
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in range(4)]
    out = np.zeros((B, len(probas)))
    for b in range(B):
        ix = np.concatenate([rng.choice(ix_, len(ix_), replace=True) for ix_ in by_class])
        for j, p in enumerate(probas):
            out[b, j] = roc_auc_score(y[ix], p[ix], multi_class='ovr', average='macro')
    return out


def spec_mask(names, nmr, spec):
    if spec == 'clinical':
        return np.array([f in CLINICAL for f in names])
    if spec == 'clinical_nmr':
        return np.array([f in CLINICAL or f in nmr for f in names])
    if spec == 'clinical_olink':
        return np.array([f in CLINICAL or (f not in nmr and f not in CLINICAL) for f in names])
    return np.ones(len(names), dtype=bool)


def check():
    required = [CASES_PATH, CONTROLS_PATH, PHENO_PATH, MANIFEST,
                ROOT / 'results/ml_13models_shap/leakage_free_metrics.json',
                EID_DIR / 'hf_cases.eid.txt', EID_DIR / 'mi_cases.eid.txt',
                EID_DIR / 'controls_no_hf_mi.eid.txt']
    pending = [TIMING_PATH, BASE / 'exports/incident_cvd/first_occurrence_dates.csv']
    print('required inputs:')
    for p in required:
        print(f"  [{'OK' if p.exists() else 'MISSING'}] {p}")
    print('mid-October data-window inputs:')
    for p in pending:
        print(f"  [{'OK' if p.exists() else 'PENDING'}] {p}")
    if all(p.exists() for p in required):
        cases = pd.read_csv(CASES_PATH, nrows=0)
        cols = list(cases.columns)
        print(f"  case CSV columns: {len(cols)} (feature rule resolvable: {sum(c.endswith('_i0') for c in cols)} p*_i0 candidates)")
    if not TIMING_PATH.exists():
        print('refit is blocked until the mid-October export + script 69 run. Plan:')
        print('  1) dx extract_dataset ... first_occurrence_dates.csv (NEXT_COMMANDS.txt route 1)')
        print('  2) python3 scripts/69_merge_first_occurrence_dates.py')
        print('  3) python3 scripts/114_incident_only_refit.py refit --stratum incident')
        print('  4) python3 scripts/114_incident_only_refit.py refit --stratum prevalent')


def refit(stratum, controls_mode):
    timing = pd.read_csv(TIMING_PATH, low_memory=False)
    timing['eid'] = norm_eid(timing['eid'])
    frame, names = load_frames(controls_mode)
    frame = frame.merge(timing[['eid', 'hf_timing', 'mi_timing']], on='eid', how='left')

    counts = {'all': frame['class'].value_counts().sort_index().to_dict()}
    mask = stratum_mask(frame, stratum)
    sub = frame.loc[mask].copy()
    cls_counts = sub['class'].value_counts().sort_index().to_dict()
    hf_t, mi_t, cls = frame['hf_timing'], frame['mi_timing'], frame['class']
    mixed = (cls == 3) & (((hf_t.eq('incident')) & (mi_t.eq('prevalent'))) |
                          ((hf_t.eq('prevalent')) & (mi_t.eq('incident'))))
    no_date = ((cls == 1) & hf_t.isna()) | ((cls == 2) & mi_t.isna()) | \
              ((cls == 3) & (hf_t.isna() | mi_t.isna()))
    other_stratum = cls.isin([1, 2, 3]) & ~mask & ~mixed & ~no_date
    excluded = {'other_stratum_cases': int(other_stratum.sum()),
                'mixed_direction_class3': int(mixed.sum()),
                'no_date': int(no_date.sum())}
    print(f'stratum {stratum}: {cls_counts} (controls mode: {controls_mode}); excluded: {excluded}', flush=True)
    for c, n in cls_counts.items():
        if c > 0 and n < 20:
            print(f'WARNING: class {c} has only {n} participants in stratum {stratum}; '
                  'bootstrap intervals will be unstable', flush=True)

    X = sub[names].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)
    y = sub['class'].to_numpy(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)

    nmr = set(json.loads(MANIFEST.read_text())['fields'])
    probas, res = {}, {}
    for spec in SPECS:
        tr, te, keep = prep(Xtr, Xte, spec_mask(names, nmr, spec))
        m = LGBMClassifier(random_state=SEED, n_jobs=16, verbose=-1, class_weight='balanced', **PARAMS)
        m.fit(tr, ytr)
        p = m.predict_proba(te)
        probas[spec] = p
        res[spec] = metrics(yte, p) | {'n_features': int(len(keep))}
        print(spec, res[spec]['auc_macro_ovr'], flush=True)

    aucs = paired_boot(yte, [probas[s] for s in SPECS])
    d = pd.DataFrame(aucs, columns=SPECS)
    incr = {k: tost(v)
            for k, v in dict(olink_over_clinical=d.clinical_olink - d.clinical,
                             nmr_over_clinical=d.clinical_nmr - d.clinical,
                             nmr_given_olink=d.combined - d.clinical_olink,
                             olink_given_nmr=d.combined - d.clinical_nmr).items()}
    out = dict(stratum=stratum, controls_mode=controls_mode,
               class_counts_all=counts['all'], class_counts_stratum=cls_counts,
               excluded=excluded, n_train=int(len(ytr)), n_test=int(len(yte)),
               spec_metrics=res, increments=incr, params=PARAMS,
               note='Incident/prevalent sensitivity; class-defining diagnoses strictly after/before p53_i0; '
                    'inherited params; 2,000 paired class-stratified test bootstraps; '
                    'equivalence = 90% paired interval inside the stated margin')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f'incident_refit_{stratum}_{controls_mode}.json').write_text(json.dumps(out, indent=2) + '\n')
    np.savez_compressed(OUT / f'incident_refit_{stratum}_{controls_mode}_probas.npz', **probas)

    rows = [dict(stratum=stratum, controls_mode=controls_mode, increment=k, point=v['point'],
                 ci90_lo=v['ci90'][0], ci90_hi=v['ci90'][1],
                 equiv_0p01=v['equivalence']['0.01']) for k, v in incr.items()]
    tsv = OUT / 'TableS22c_incident_refit_increments.tsv'
    header = not tsv.exists()
    pd.DataFrame(rows).to_csv(tsv, sep='\t', index=False, mode='a', header=header)
    print(json.dumps({k: dict(point=round(v['point'], 5), ci90=[round(x, 5) for x in v['ci90']],
                              equiv=v['equivalence']['0.01']) for k, v in incr.items()}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['check', 'refit'])
    ap.add_argument('--stratum', choices=['incident', 'prevalent'])
    ap.add_argument('--controls', choices=['sampled', 'all'], default='sampled')
    args = ap.parse_args()
    if args.mode == 'check':
        check()
    else:
        assert args.stratum, '--stratum required'
        refit(args.stratum, args.controls)


if __name__ == '__main__':
    main()

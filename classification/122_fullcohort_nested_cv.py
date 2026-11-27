#!/usr/bin/env python3
"""Full-cohort nested cross-validation of the four modality specifications.

Revision response to the editorial critique that the primary 4-class model was
evaluated on an arbitrary seed-42 5,000-control subsample with inherited
hyperparameters and a fixed test split.

Design (staged for the revision, mirrors scripts 74/107/108):
- Cohort: full co-measured cohort (52,995; all 48,688 controls, all cases) —
  NO control downsampling.
- Outer loop: 5-fold stratified CV (seed 42). All reported metrics are
  out-of-fold (OOF): every participant is scored exactly once by a model that
  never saw it in training or tuning.
- Inner loop: 3-fold stratified CV inside each outer-train partition;
  Optuna (TPE, 20 trials, seed = 10,000 + outer fold) maximizes mean
  weighted-F1 over the inner folds. The search space is the script-74/107
  space, but tuning is performed independently per modality specification so
  no block inherits parameters tuned on a different feature space.
- Preprocessing inside every fit: >50% missingness filter + median imputation
  fitted on the training rows of that fit only.
- Reports per spec: OOF macro AUC (OvR), macro/weighted F1, balanced accuracy,
  per-class AUC and AP, per-class Brier score, 10-bin calibration intercept/
  slope, argmax confusion matrix, and a class-prior-corrected confusion matrix
  (Saerens–Latinne–Guillaume rescaling to cohort proportions).
- Paired increments between specifications: 2,000 class-stratified OOF
  bootstraps (seed 430,030) -> point, 95/90% intervals, two-sided bootstrap
  p-value, TOST equivalence at +/-0.005/0.01/0.02.

Usage:
  python3 122_fullcohort_nested_cv.py --spec combined        # per-spec run
  python3 122_fullcohort_nested_cv.py --spec all             # sequential
  python3 122_fullcohort_nested_cv.py summarize              # after specs done
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v9_sensitivity'
CACHE = OUT / 'fullcohort_feature_raw.npz'
MANIFEST = ROOT / 'results/v8_revision_2026-09-29/nmr_assay_manifest.json'
CLINICAL = {'sex', 'age', 'bmi'}
SPECS = ['clinical', 'clinical_olink', 'clinical_nmr', 'combined']
N_OUTER, N_INNER, N_TRIALS = 5, 3, 20
SEED, BOOT_SEED, B = 42, 430030, 2000
N_JOBS = int(__import__('os').environ.get('NCV_NJOBS', '16'))


def load_matrix():
    z = np.load(CACHE, allow_pickle=True)
    X, y, names = z['X'], z['y'], list(z['feature_names'])
    nmr = set(json.loads(MANIFEST.read_text())['fields'])
    sel = [i for i, f in enumerate(names)
           if not re.fullmatch(r'p\d+_i0', f) or f in nmr]
    return X[:, sel], y, [names[i] for i in sel], nmr


def spec_mask(names, nmr, spec):
    if spec == 'clinical':
        return np.array([f in CLINICAL for f in names])
    if spec == 'clinical_nmr':
        return np.array([f in CLINICAL or f in nmr for f in names])
    if spec == 'clinical_olink':
        return np.array([f in CLINICAL or (f not in nmr and f not in CLINICAL)
                         for f in names])
    return np.ones(len(names), dtype=bool)


def fit_predict(Xtr, ytr, Xte, params):
    keep = np.flatnonzero(np.isnan(Xtr).mean(axis=0) <= .5)
    imp = SimpleImputer(strategy='median').fit(Xtr[:, keep])
    m = LGBMClassifier(random_state=SEED, n_jobs=N_JOBS, verbose=-1,
                       class_weight='balanced', **params)
    m.fit(imp.transform(Xtr[:, keep]), ytr)
    return m.predict_proba(imp.transform(Xte[:, keep])), int(len(keep))


def objective(X, y, mask, inner):
    def obj(trial):
        p = dict(n_estimators=trial.suggest_int('n_estimators', 50, 300),
                 learning_rate=trial.suggest_float('learning_rate', 0.01, 0.3),
                 num_leaves=trial.suggest_int('num_leaves', 10, 100),
                 max_depth=trial.suggest_int('max_depth', 3, 15),
                 subsample=trial.suggest_float('subsample', 0.6, 1.0),
                 colsample_bytree=trial.suggest_float('colsample_bytree', 0.6, 1.0),
                 reg_alpha=trial.suggest_float('reg_alpha', 0.0, 10.0),
                 reg_lambda=trial.suggest_float('reg_lambda', 0.0, 10.0),
                 min_child_samples=trial.suggest_int('min_child_samples', 10, 100))
        scores = []
        for itr, ivl in inner.split(X, y):
            proba, _ = fit_predict(X[itr][:, mask], y[itr],
                                   X[ivl][:, mask], p)
            scores.append(f1_score(y[ivl], proba.argmax(1), average='weighted'))
        return float(np.mean(scores))
    return obj


def brier_multiclass(y, proba):
    return {str(c): float(brier_score_loss((y == c).astype(int), proba[:, c]))
            for c in range(proba.shape[1])}


def calibration_stats(y, proba, n_bins=10):
    out = {}
    for c in range(proba.shape[1]):
        truth, pred = (y == c).astype(float), proba[:, c]
        bins = np.quantile(pred, np.linspace(0, 1, n_bins + 1))
        bins[0], bins[-1] = -1e-9, 1 + 1e-9
        bx = np.clip(np.digitize(pred, bins) - 1, 0, n_bins - 1)
        mp = np.array([pred[bx == b].mean() if (bx == b).any() else np.nan
                       for b in range(n_bins)])
        mt = np.array([truth[bx == b].mean() if (bx == b).any() else np.nan
                       for b in range(n_bins)])
        ok = ~np.isnan(mp)
        if ok.sum() >= 2:
            slope, intercept = np.polyfit(mp[ok], mt[ok], 1)
        else:
            slope, intercept = np.nan, np.nan
        out[str(c)] = dict(slope=float(slope), intercept=float(intercept),
                           ece=float(np.nansum(np.abs(mt - mp) *
                                               np.bincount(bx, minlength=n_bins)) / len(pred)))
    return out


def prior_corrected_cm(y, proba, cohort_prior):
    """argmax after Saerens-Latinne-Guillaume prior correction.

    class_weight='balanced' gives an effective training prior of ~0.25 per
    class; recorded-status cohort proportions are ~0.92/0.04/0.03/0.01.
    Dividing predicted odds by the effective training prior and multiplying
    by the cohort prior yields the prevalence-calibrated decision rule the
    reviewer asked for (EM-free closed-form; sufficient as a diagnostic of
    how much of the argmax degeneracy is prior shift vs. inseparability).
    """
    eff_train_prior = np.full(4, 0.25)
    odds = proba * (cohort_prior / eff_train_prior)
    corrected = odds / odds.sum(axis=1, keepdims=True)
    pred = corrected.argmax(1)
    return confusion_matrix(y, pred).tolist()


def class_metrics(y, proba):
    pred = proba.argmax(1)
    d = dict(auc_macro_ovr=float(roc_auc_score(y, proba, multi_class='ovr',
                                               average='macro')),
             f1_macro=float(f1_score(y, pred, average='macro')),
             f1_weighted=float(f1_score(y, pred, average='weighted')),
             balanced_accuracy=float(balanced_accuracy_score(y, pred)),
             brier_overall=float(np.mean([(brier_score_loss((y == c).astype(int),
                                                          proba[:, c]))
                                          for c in range(4)])),
             brier_per_class=brier_multiclass(y, proba),
             calibration=calibration_stats(y, proba),
             confusion_matrix=confusion_matrix(y, pred).tolist())
    for c in range(4):
        yy = (y == c).astype(int)
        d[f'auc_class_{c}'] = float(roc_auc_score(yy, proba[:, c]))
        d[f'ap_class_{c}'] = float(average_precision_score(yy, proba[:, c]))
        d[f'recall_class_{c}'] = float((pred[y == c] == c).mean())
    return d


def paired_boot(y, probas):
    rng = np.random.default_rng(BOOT_SEED)
    by_class = [np.flatnonzero(y == c) for c in range(4)]
    out = np.zeros((B, len(probas)))
    for b in range(B):
        ix = np.concatenate([rng.choice(ix_, len(ix_), replace=True)
                             for ix_ in by_class])
        for j, p in enumerate(probas):
            out[b, j] = roc_auc_score(y[ix], p[ix], multi_class='ovr',
                                      average='macro')
    return out


def incr_stats(d):
    lo90, hi90 = np.quantile(d, [.05, .95])
    p_two = float(2 * min((d <= 0).mean(), (d >= 0).mean()))
    return dict(point=float(d.mean()),
                ci95=[float(x) for x in np.quantile(d, [.025, .975])],
                ci90=[float(lo90), float(hi90)],
                p_boot=p_two,
                equivalence={str(m): bool(lo90 > -m and hi90 < m)
                             for m in (0.005, 0.01, 0.02)})


def run_spec(spec, X, y, names, nmr):
    t0 = time.time()
    mask = spec_mask(names, nmr, spec)
    outer = StratifiedKFold(N_OUTER, shuffle=True, random_state=SEED)
    oof = np.zeros((len(y), 4), dtype=np.float32)
    folds, best_params = [], []
    for k, (tr, te) in enumerate(outer.split(X, y)):
        inner = StratifiedKFold(N_INNER, shuffle=True,
                                random_state=SEED + 1 + k)
        study = optuna.create_study(
            direction='maximize',
            sampler=optuna.samplers.TPESampler(seed=10_000 + k))
        study.optimize(objective(X[tr], y[tr], mask, inner),
                       n_trials=N_TRIALS, show_progress_bar=False)
        proba, nfeat = fit_predict(X[tr][:, mask], y[tr],
                                 X[te][:, mask], study.best_params)
        oof[te] = proba
        best_params.append(study.best_params)
        folds.append(dict(outer_fold=k, n_train=int(len(tr)),
                          n_test=int(len(te)), n_features=nfeat,
                          inner_cv_f1w=float(study.best_value),
                          best_params=study.best_params))
        print(f'[{spec}] outer {k}: inner F1w={study.best_value:.4f} '
              f'nfeat={nfeat} elapsed={time.time()-t0:.0f}s', flush=True)
    met = class_metrics(y, oof)
    cohort_prior = np.bincount(y, minlength=4) / len(y)
    met['confusion_matrix_prior_corrected'] = prior_corrected_cm(
        y, oof, cohort_prior)
    out = dict(spec=spec, n_outer=N_OUTER, n_inner=N_INNER,
               n_trials=N_TRIALS, folds=folds, metrics=met,
               class_counts=np.bincount(y).tolist(),
               cohort_prior=cohort_prior.tolist(),
               note='Nested 5x3 CV on the full co-measured cohort; per-spec '
                    'Optuna tuning inside each outer-train partition; all '
                    'metrics out-of-fold; seed 42 splits; TPE seed 10000+k.')
    np.savez_compressed(OUT / f'nested_cv_probas_{spec}.npz', oof=oof)
    (OUT / f'nested_cv_{spec}.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f'[{spec}] DONE macro AUC {met["auc_macro_ovr"]:.4f} '
          f'F1 {met["f1_macro"]:.4f} ({time.time()-t0:.0f}s)', flush=True)


def summarize(names, nmr):
    probas = {s: np.load(OUT / f'nested_cv_probas_{s}.npz')['oof']
              for s in SPECS}
    y = np.load(CACHE, allow_pickle=True)['y']
    aucs = paired_boot(y, [probas[s] for s in SPECS])
    d = pd.DataFrame(aucs, columns=SPECS)
    incr = {k: incr_stats(v) for k, v in dict(
        olink_over_clinical=d.clinical_olink - d.clinical,
        nmr_over_clinical=d.clinical_nmr - d.clinical,
        nmr_given_olink=d.combined - d.clinical_olink,
        olink_given_nmr=d.combined - d.clinical_nmr).items()}
    rows = [dict(increment=k, point=v['point'], ci90_lo=v['ci90'][0],
                 ci90_hi=v['ci90'][1], ci95_lo=v['ci95'][0],
                 ci95_hi=v['ci95'][1], p_boot=v['p_boot'],
                 equiv_0p005=v['equivalence']['0.005'],
                 equiv_0p01=v['equivalence']['0.01'],
                 equiv_0p02=v['equivalence']['0.02'])
            for k, v in incr.items()]
    pd.DataFrame(rows).to_csv(OUT / 'TableS22_nested_cv_increments.tsv',
                              sep='\t', index=False)
    (OUT / 'nested_cv_increments.json').write_text(
        json.dumps(incr, indent=2) + '\n')
    print(json.dumps({k: dict(point=round(v['point'], 5),
                              ci90=[round(x, 5) for x in v['ci90']],
                              p=round(v['p_boot'], 5))
                      for k, v in incr.items()}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', nargs='?', default='run',
                    choices=['run', 'summarize'])
    ap.add_argument('--spec', choices=SPECS + ['all'], default='all')
    args = ap.parse_args()
    X, y, names, nmr = load_matrix()
    if args.mode == 'summarize':
        summarize(names, nmr)
        return
    todo = SPECS if args.spec == 'all' else [args.spec]
    for spec in todo:
        run_spec(spec, X, y, names, nmr)


if __name__ == '__main__':
    main()

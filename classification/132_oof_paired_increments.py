"""Paired OOF increment analysis across the four nested-CV specs.

Uses stored out-of-fold probabilities (each participant scored once by the
outer-fold model that did not train on it) to compute paired AUC increments
with participant-level bootstrap CIs and TOST at 0.005/0.01/0.02 — the same
contrast structure as the fixed-split and full-cohort analyses.

Output: results/v9_sensitivity/TableS37_oof_paired_increments.tsv
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "inc114", ROOT / "scripts/114_incident_only_refit.py")
inc = importlib.util.module_from_spec(_spec)
sys.modules["inc114"] = inc
_spec.loader.exec_module(inc)

OUT = ROOT / 'results/v9_sensitivity'
SPECS = ['clinical', 'clinical_olink', 'clinical_nmr', 'combined']

y = np.load(OUT / 'fullcohort_feature_raw.npz', allow_pickle=True)['y']
assert len(y) == 52995

probas, aucs = {}, {}
for s in SPECS:
    p = np.load(OUT / f'nested_cv_probas_{s}.npz')['oof']
    assert p.shape == (len(y), 4)
    probas[s] = p
    aucs[s] = roc_auc_score(y, p, multi_class='ovr', average='macro')
print('sanity OOF macro-AUCs:',
      {s: round(v, 5) for s, v in aucs.items()}, flush=True)

from scipy.stats import rankdata

rng = np.random.default_rng(inc.SEED)
B = 2000
n = len(y)
classes = np.unique(y)
# Precompute midranks once per spec/class (Mann-Whitney identity with
# roc_auc_score ovr-macro); bootstrap then resamples rank vectors.
ranks = {s: np.stack([rankdata(probas[s][:, k]) for k in classes], axis=1)
         for s in SPECS}
yoh = np.stack([(y == k).astype(float) for k in classes], axis=1)

boot = np.empty((B, len(SPECS)))
for b in range(B):
    idx = rng.integers(0, n, n)
    yb = yoh[idx]
    nk = yb.sum(0)
    for j, s in enumerate(SPECS):
        rb = ranks[s][idx]
        auc_k = ((rb * yb).sum(0) - nk * (nk + 1) / 2) / (nk * (n - nk))
        boot[b, j] = auc_k.mean()
d = pd.DataFrame(boot, columns=SPECS)

pairs = dict(
    olink_over_clinical=d.clinical_olink - d.clinical,
    nmr_over_clinical=d.clinical_nmr - d.clinical,
    combined_over_clinical=d.combined - d.clinical,
    nmr_given_olink=d.combined - d.clinical_olink,
    olink_given_nmr=d.combined - d.clinical_nmr,
)
rows = []
for k, v in pairs.items():
    point = float(v.mean())
    ci90 = [float(np.quantile(v, .05)), float(np.quantile(v, .95))]
    ci95 = [float(np.quantile(v, .025)), float(np.quantile(v, .975))]
    eq = {str(m): bool(ci90[0] > -m and ci90[1] < m)
          for m in (0.005, 0.01, 0.02)}
    rows.append(dict(increment=k, point=round(point, 5),
                     ci90_lo=round(ci90[0], 5), ci90_hi=round(ci90[1], 5),
                     ci95_lo=round(ci95[0], 5), ci95_hi=round(ci95[1], 5),
                     equiv_0p005=eq['0.005'], equiv_0p01=eq['0.01'],
                     equiv_0p02=eq['0.02']))
    print(k, round(point, 5), [round(x, 5) for x in ci90], eq, flush=True)
pd.DataFrame(rows).to_csv(OUT / 'TableS37_oof_paired_increments.tsv',
                          sep='\t', index=False)
print('wrote TableS37')

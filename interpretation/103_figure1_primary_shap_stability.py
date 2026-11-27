#!/usr/bin/env python3
"""Fig02 v9 revision: primary-task SHAP ranking + stability (review N01).

Replaces the historical exploratory panels (benchmarks, restricted-503 SHAP,
pre-correction confusion matrix) with the corrected four-class LightGBM
results: single-fit mean |SHAP|, bootstrap IQR and top-20 retention across
50 resamples, and the corrected confusion matrix. The secondary L1 lineage
panel moved to supplementary Figure S6 (v9 packaging). Reads
v8_revision_2026-09-29 aggregate artifacts plus
v9_sensitivity/binary_endpoint_ceilings.tsv for panel D.

Each panel is drawn on a standalone 8 cm x 8 cm canvas and saved as an SVG
atom; figatom.compose assembles the final figure and adds the letter labels.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import figatom
import figstyle as fs

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / 'manuscript/imetaMed_v1'
FIG = PKG / 'latex/figures'
V8 = ROOT / 'results/v8_revision_2026-09-29'

INK = fs.INK; MUTED = fs.MUTED
CLIN = fs.C_CLIN; OLINK = fs.C_OLINK; NMR = fs.C_NMR

LABELS = {
    'ntprobnp': 'NT-proBNP', 'age': 'Age', 'gdf15': 'GDF15', 'ren': 'Renin',
    'sex': 'Sex', 'nppb': 'NPPB (assay)', 'mmp12': 'MMP12', 'adgrg2': 'ADGRG2',
    'ager': 'AGER', 'p23611_i0': 'IDL CE/total-lipid ratio', 'wfdc2': 'WFDC2',
    'plaur': 'PLAUR', 'art3': 'ART3', 'havcr1': 'HAVCR1', 'cdh22': 'CDH22',
    'bmi': 'BMI',
}


def ftype(f):
    if f in ('age', 'sex', 'bmi'):
        return CLIN
    if f.startswith('p') and '_i0' in f:
        return NMR
    return OLINK


def ptitle(ax, title, fs=8.5):
    ax.annotate(title, xy=(0, 1.02), xycoords='axes fraction',
                fontsize=fs, va='bottom', ha='left', color=INK)


def main():
    stab = pd.read_csv(V8 / 'primary_shap_stability.tsv', sep='\t')
    boot = pd.read_csv(V8 / 'primary_bootstrap_metrics.tsv', sep='\t')
    met = json.load(open(V8 / 'primary_ml_metrics.json'))
    prm = met['primary']
    cm = np.asarray(prm['confusion_matrix'])
    assert cm.sum() == met['n_test'] == 1862
    assert met['test_class_counts'] == [1000, 436, 292, 134]

    top = stab.head(12).iloc[::-1]
    names = [LABELS.get(f, f.upper()) for f in top.feature]
    colors = [ftype(f) for f in top.feature]
    yy = np.arange(len(top))

    fs.apply_publication_style(fs.ATOM_STYLE)
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9,
                         'axes.labelsize': 8})
    atoms = []

    # A: corrected-model SHAP ranking with bootstrap IQR
    fig, ax = figatom.panel_fig(8.25, 8.25)
    ax.barh(yy, top.mean_abs_shap, color=colors, height=.66,
            edgecolor='black', linewidth=fs.edge_lw())
    ax.errorbar(top.bootstrap_median, yy,
                xerr=np.c_[top.bootstrap_median - top.bootstrap_q25,
                           top.bootstrap_q75 - top.bootstrap_median].T,
                fmt='none', ecolor=fs.MUTED, elinewidth=0.8, capsize=2, zorder=3)
    ax.set_yticks(yy, names, fontsize=7.2)
    ptitle(ax, 'Contribution ranking')
    ax.legend(handles=[Line2D([0], [0], marker='s', ls='', mfc=OLINK,
                              mec='black', label='Olink protein'),
                       Line2D([0], [0], marker='s', ls='', mfc=NMR,
                              mec='black', label='NMR field'),
                       Line2D([0], [0], marker='s', ls='', mfc=CLIN,
                              mec='black', label='Clinical'),
                       Line2D([0], [0], color=fs.MUTED, lw=0.8,
                              label='Bootstrap IQR')],
              fontsize=5.8, loc='lower right', frameon=False, handletextpad=0.3,
              borderpad=0.15, labelspacing=0.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=6.5)
    atoms.append(figatom.save_panel(fig, 'Fig02_Primary_FourClass_SHAP_Stability', 'A'))

    # B: top-20 retention frequency across the 50 resamples
    fig, ax = figatom.panel_fig(8.25, 8.25)
    ax.barh(yy, top.top20_frequency, color=colors, height=.66,
            edgecolor='black', linewidth=fs.edge_lw())
    for y, f in zip(yy, top.top20_frequency):
        ax.text(f + .03, y, f'{f:.2f}', va='center', fontsize=6.3, color=MUTED)
    ax.set_yticks(yy, names, fontsize=7.2)
    ax.set_xlim(0, 1.12)
    ax.axvline(1.0, ls='--', lw=0.7, color=fs.PALETTE['red_strong'])
    ptitle(ax, 'Conditional rank stability')
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=6.5)
    atoms.append(figatom.save_panel(fig, 'Fig02_Primary_FourClass_SHAP_Stability', 'B'))

    # C: corrected four-class confusion matrix
    fig, ax = figatom.panel_fig(8.25, 8.25)
    norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(norm, cmap='RdBu_r', norm=mcolors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1), aspect='auto')
    short = ['Control', 'HF only', 'MI only', 'HF + MI']
    ax.set_xticks(range(4), short, rotation=35, ha='right', fontsize=6.5)
    ax.set_yticks(range(4), short, fontsize=6.5)
    for i in range(4):
        for j in range(4):
            rgba = im.cmap(im.norm(norm[i, j]))
            lum = .299 * rgba[0] + .587 * rgba[1] + .114 * rgba[2]
            ax.text(j, i, f'{cm[i, j]}\n{norm[i, j] * 100:.0f}%',
                    ha='center', va='center', fontsize=6.2,
                    color=fs.INK if lum > .55 else 'white')
    ax.set_xlabel("Predicted class\nn = {:,} test; macro-OVR AUC {:.3f}".format(
                      met['n_test'], prm['auc_macro_ovr']), fontsize=6.5)
    ax.set_ylabel('Recorded class', fontsize=7)
    ptitle(ax, 'Held-out four-class performance')
    atoms.append(figatom.save_panel(fig, 'Fig02_Primary_FourClass_SHAP_Stability', 'C'))

    # D: binary resolution ceilings — detection vs subtype separation
    fig, ax = figatom.panel_fig(8.25, 8.25)
    bdf = pd.read_csv(ROOT / 'results/v9_sensitivity/binary_endpoint_ceilings.tsv',
                      sep='\t')
    order = ['control_vs_any_case', 'control_vs_HF_only', 'control_vs_MI_only',
             'control_vs_HF_MI', 'MI_only_vs_HF_MI', 'HF_only_vs_HF_MI']
    labels = {'control_vs_any_case': 'Any case vs control',
              'control_vs_HF_only': 'HF only vs control',
              'control_vs_MI_only': 'MI only vs control',
              'control_vs_HF_MI': 'HF + MI vs control',
              'MI_only_vs_HF_MI': 'HF + MI vs MI only',
              'HF_only_vs_HF_MI': 'HF + MI vs HF only'}
    bdf = bdf.set_index('contrast').loc[order].reset_index()
    kind = ['detect', 'detect', 'detect', 'detect', 'sep', 'sep']
    yy2 = np.arange(len(bdf))
    ax.barh(yy2, bdf.auc - .5, left=.5, height=.6,
            color=[OLINK if k == 'detect' else fs.C_CONTRAST for k in kind],
            edgecolor='black', linewidth=fs.edge_lw())
    for y, v, ap in zip(yy2, bdf.auc, bdf.ap):
        ax.text(v + .008, y, f'{v:.3f}  (AP {ap:.2f})', va='center',
                fontsize=6.2, color=MUTED)
    ax.axvline(.5, color=fs.FAINT, lw=.7)
    ax.axvspan(.7, .9, color=OLINK, alpha=.04, lw=0)
    ax.set_yticks(yy2, [labels[c] for c in bdf.contrast], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(.5, 1.2)
    ax.set_xlabel('Binary test AUC\n(same split, inherited parameters)', fontsize=6.5)
    ax.legend(handles=[Line2D([0], [0], marker='s', ls='', mfc=OLINK,
                              mec='black', label='Disease vs control'),
                       Line2D([0], [0], marker='s', ls='', mfc=fs.C_CONTRAST,
                              mec='black', label='HF + MI vs single disease')],
              fontsize=5.8, loc='upper center', bbox_to_anchor=(0.5, -0.24),
              frameon=False, handletextpad=0.3, borderpad=0.15,
              labelspacing=0.2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=6.5)
    ptitle(ax, 'What the task can resolve')
    atoms.append(figatom.save_panel(fig, 'Fig02_Primary_FourClass_SHAP_Stability', 'D'))

    stem = 'Fig02_Primary_FourClass_SHAP_Stability'
    figatom.compose(stem, atoms, ncols=2, cell_cm=8.25)

    # Supplementary Figure S6: L1 selection lineage (moved out of the main
    # figure in v9; content unchanged from the former Fig01 panel D)
    fig_s, ax = figatom.panel_fig(8.25, 8.25); ax.axis('off')
    ax.annotate('Secondary L1 selection lineage', xy=(0, 1.02),
                xycoords='axes fraction', fontsize=9, fontweight='bold',
                va='bottom', ha='left', color=INK)
    boxes = [(.72, 'Composite training: n = 37,096\n3,180 candidate variables\n'
                   'Training-set L1 selection: C = 0.001'),
             (.43, 'Nine analytes retained\n8 proteins + XS-VLDL CE/total-lipid ratio\n'
                   'No recorded SHAP shortlist gate'),
             (.14, 'Endpoint models: names retained\nAny HF coefficients re-estimated\n'
                   'Test n = 15,473; cases = 866')]
    for yy0, txt in boxes:
        ax.add_patch(FancyBboxPatch((.02, yy0), .96, .21,
                                    boxstyle='round,pad=0.012',
                                    facecolor=fs.PALETTE['neutral'], alpha=.35,
                                    edgecolor=fs.MUTED,
                                    transform=ax.transAxes))
        ax.text(.5, yy0 + .105, txt, ha='center', va='center',
                transform=ax.transAxes, fontsize=7.4)
    for upper, lower in [(.72, .64), (.43, .35)]:
        ax.annotate('', xy=(.5, lower), xytext=(.5, upper),
                    xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', color=fs.MUTED))
    ax.text(.5, .025, 'Prior exploration included 6,208 current test participants',
            ha='center', transform=ax.transAxes, fontsize=6.5, color=MUTED)

    stem_s = 'FigureS6_L1_Selection_Lineage'
    atom_s = figatom.save_panel(fig_s, stem_s, 'main')
    figatom.compose(stem_s, [atom_s], ncols=1, cell_cm=8.25, labels=[''])


if __name__ == '__main__':
    main()

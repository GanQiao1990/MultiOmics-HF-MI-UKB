#!/usr/bin/env python3
"""Regenerate the AlphaGenome main figure with the project Arial fonts."""
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = Path('/home/qiao/biobank/alphagenome_analysis')
SOURCE = SOURCE_ROOT / 'make_alphagenome_figure.py'

import figstyle as fs

spec = importlib.util.spec_from_file_location('alphagenome_figure', SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.HERE = SOURCE_ROOT
module.RES = SOURCE_ROOT / 'results'
module.OUT = ROOT / 'manuscript/imetaMed_v1/latex/figures'


def arial_style(font_size=9, axes_linewidth=1.2):
    style = fs.FigureStyle(font_size=font_size, axes_linewidth=axes_linewidth)
    fs.apply_publication_style(style)
    module.plt.rcParams.update({
        'xtick.major.width': axes_linewidth * 0.6,
        'ytick.major.width': axes_linewidth * 0.6,
    })


module.apply_publication_style = arial_style
module.main()

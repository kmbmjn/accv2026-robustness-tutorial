"""Inline figure and printable table settings shared by the notebooks."""

import matplotlib.pyplot as plt
from matplotlib_inline.backend_inline import set_matplotlib_formats

INK, GRAY = "#20272d", "#8b949b"
BLUE = "#216eaf"

DEFAULT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10.5,
    "axes.titlesize": 11,
    "figure.titlesize": 12,
    "axes.titleweight": "normal",
    "figure.titleweight": "normal",
    "axes.titlepad": 5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#a6adb2",
    "xtick.color": "#49515a",
    "ytick.color": "#49515a",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "#e3e6e8",
    "grid.linewidth": 0.65,
    "lines.linewidth": 2,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.columnspacing": 1.3,
    "legend.borderaxespad": 0.35,
    "figure.constrained_layout.w_pad": 0.045,
    "figure.constrained_layout.h_pad": 0.035,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
}


def configure_plots(style=DEFAULT_STYLE, *, image_format="png"):
    plt.switch_backend("module://matplotlib_inline.backend_inline")
    plt.rcParams.update(style)
    set_matplotlib_formats(image_format)


def configure_tables():
    import pandas as pd

    pd.set_option("styler.render.repr", "latex")
    pd.set_option("styler.format.escape", "latex")


def show_figure(filename, width):
    """Embed a local figure in the saved output for Jupyter, GitHub and Colab."""
    from IPython.display import Image, display

    from . import ASSETS

    display(Image(filename=str(ASSETS / "figures" / filename), width=width))

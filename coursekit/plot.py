"""One plot style for the whole course. Colours are a colour-blind-checked categorical order."""
import matplotlib as mpl
import matplotlib.pyplot as plt


class C:
    blue, orange, aqua, yellow, magenta, green, violet, red = (
        "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
    ink, muted, grid = "#191919", "#666666", "#e4e4e1"


def style():
    """Call once at the top of a notebook."""
    mpl.rcParams.update({
        "figure.figsize": (7.2, 3.8), "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white", "figure.constrained_layout.use": True,
        "axes.prop_cycle": mpl.cycler(color=[C.blue, C.orange, C.aqua, C.yellow, C.magenta, C.green, C.violet, C.red]),
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": C.muted, "axes.linewidth": .8,
        "axes.grid": True, "grid.color": C.grid, "grid.linewidth": .7, "axes.axisbelow": True,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": C.muted,
        "text.color": C.ink, "xtick.color": C.muted, "ytick.color": C.muted, "font.size": 10,
        "lines.linewidth": 2, "legend.frameon": False, "image.cmap": "Blues",
    })
    return plt

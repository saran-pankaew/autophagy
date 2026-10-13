"""Shared figure style and export for the manuscript notebooks.

Every figure is drawn in Helvetica and written to ``plots/<notebook>/<name>.svg`` and
``plots/<notebook>/<name>.png`` (600 dpi), with ``plots/`` at the repository root.

    import plot_style
    plot_style.setup("01_analysis_boolean_core")
    ...
    plot_style.save_fig(fig, "truth_table")            # matplotlib figure
    plot_style.save_graph(A, "full_network", "dot")    # pygraphviz AGraph

Import it before any ``os.chdir`` in the notebook: the output folder is resolved from this
file's location, so later changes of working directory do not move it.
"""
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

FONT = "Helvetica"
DPI = 600
PLOTS_DIR = Path(__file__).resolve().parents[2] / "plots"

_out_dir = None


def setup(notebook):
    """Set Helvetica as the matplotlib font and create ``plots/<notebook>/``."""
    global _out_dir
    mpl.rcParams.update({
        # DejaVu Sans only supplies glyphs Helvetica lacks (e.g. → and ⊣); the fallback needs the
        # families listed here explicitly, not via the generic "sans-serif"
        "font.family": [FONT, "DejaVu Sans"],
        "font.sans-serif": [FONT, "DejaVu Sans"],   # used by networkx labels (font_family="sans-serif")
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "svg.fonttype": "none",     # keep text as text in the SVG, so labels stay editable
        "pdf.fonttype": 42,
    })
    _out_dir = PLOTS_DIR / notebook
    _out_dir.mkdir(parents=True, exist_ok=True)
    return _out_dir


def _path(name, ext):
    if _out_dir is None:
        raise RuntimeError("call plot_style.setup(<notebook name>) first")
    return _out_dir / f"{name}.{ext}"


def save_fig(fig, name):
    """Write a matplotlib figure as SVG and 600-dpi PNG."""
    for ext in ("svg", "png"):
        fig.savefig(_path(name, ext), dpi=DPI, bbox_inches="tight")


@contextmanager
def save_shown(name):
    """Save the figure a library function shows itself (and does not return) under `name`."""
    show = plt.show

    def save_then_show(*args, **kwargs):
        save_fig(plt.gcf(), name)
        show(*args, **kwargs)

    plt.show = save_then_show
    try:
        yield
    finally:
        plt.show = show


def use_helvetica(A):
    """Default every graph, cluster, node and edge label of a pygraphviz AGraph to Helvetica."""
    for attrs in (A.graph_attr, A.node_attr, A.edge_attr):
        if not attrs.get("fontname"):
            attrs["fontname"] = FONT
    return A


def save_graph(A, name, prog="dot", args=""):
    """Lay out a pygraphviz AGraph with `prog` and write it as SVG and 600-dpi PNG."""
    use_helvetica(A)
    A.draw(str(_path(name, "svg")), format="svg", prog=prog, args=args)
    A.draw(str(_path(name, "png")), format="png", prog=prog, args=f"{args} -Gdpi={DPI}".strip())

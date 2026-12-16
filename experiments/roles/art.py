import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from analyse import OUT, TAB, names

INK = "#15283D"
TEXT = "#425469"
GREY = "#8596A9"
LINE = "#DCE3E9"
PURPLE = "#652ABE"
TEAL = "#00796E"
ORANGE = "#BD520B"
LILAC = "#AD92D7"
BLUE = "#2973B1"
PALE = "#F4F6F9"
cmap = LinearSegmentedColormap.from_list(
    "route", [ORANGE, "#F2B885", "#FAF8F5", "#B8A0E5", PURPLE]
)
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": LINE,
        "axes.labelsize": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "xtick.color": TEXT,
        "ytick.color": TEXT,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "ytick.major.pad": 6,
        "xtick.major.pad": 6,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "prefix2026",
        "axes.unicode_minus": True,
        "figure.facecolor": "white",
        "figure.dpi": 110,
    }
)


def save(fig, name):
    d = OUT / "figures"
    d.mkdir(exist_ok=True)
    for typ in ["svg", "png", "pdf"]:
        fig.savefig(
            d / (name + "." + typ), dpi=210, bbox_inches="tight", pad_inches=0.16
        )
    fig.savefig(
        OUT / ("check-" + name + ".png"), dpi=103, bbox_inches="tight", pad_inches=0.16
    )
    plt.close(fig)


def heading(f, title, note, top=0.98):
    f.text(0.02, top, title, fontsize=17, weight="bold", va="top")
    f.text(0.02, top - 0.061, note, fontsize=10.5, color=TEXT, va="top")


def ygrid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.8, color=LINE)


def panel(ax, label):
    ax.set_title(label, loc="left", pad=14)


def pct(ax, points):
    ax.set_yticks(points, [str(x) + "%" for x in points])

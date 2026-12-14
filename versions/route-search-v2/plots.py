"""Generate the static scientific figures from the offline evaluation tables."""

import csv
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from audit import OUT

mpl.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "font.size": 12.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#8C939B",
        "axes.labelcolor": "#192736",
        "xtick.color": "#192736",
        "ytick.color": "#192736",
        "text.color": "#192736",
        "figure.facecolor": "white",
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
    }
)
MODELS = ["qwen", "olmo"]
COLORS = ["#026F9C", "#D48121"]
LABELS = ["Qwen3.6-27B", "OLMo-3-7B-Instruct"]


def rows(model, file):
    with open(OUT / model / (file + ".csv")) as f:
        return list(csv.DictReader(f))


def save(fig, key):
    for ext in ["pdf", "png"]:
        fig.savefig(
            OUT / (key + "." + ext),
            dpi=210 if ext == "png" else 145,
            bbox_inches="tight",
            pad_inches=0.15,
        )
    plt.close(fig)


def main():
    ci = [{r["method"]: r for r in rows(m, "uncertainty")} for m in MODELS]
    groups = [
        (
            "A   Original top-ten lists",
            [
                ("Seven layers\ncurrent token", "jpp.seven.plain"),
                ("All layers\ncurrent token", "jpp.current.plain"),
                ("Prefix\nsearch", "jpp.final.strict"),
            ],
        ),
        (
            "B   Context scores and word deduplication",
            [
                ("Seven layers\n+ spelling", "jpp.blend.seven.full"),
                ("Lookback\n+ spelling", "jpp.blend.time.full"),
                ("Seven layers\n+ ranker", "jpp.fusion.seven.learned"),
                ("Prefix\n+ ranker", "jpp.ranker.form_word"),
            ],
        ),
    ]
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 4.7), sharey=True, gridspec_kw=dict(width_ratios=[3, 4])
    )
    fig.subplots_adjust(left=0.065, right=0.99, top=0.78, bottom=0.216, wspace=0.115)
    fig.legend(
        handles=[Patch(color=c, label=l) for c, l in zip(COLORS, LABELS)],
        loc="upper center",
        ncol=2,
        frameon=False,
        handlelength=1.55,
        columnspacing=2.3,
        fontsize=13.5,
        bbox_to_anchor=(0.53, 1.015),
    )
    for ax, (title, series) in zip(axes, groups):
        x = np.arange(len(series))
        ax.set_title(title, loc="left", fontsize=15, pad=14)
        ax.set_ylim(0, 107)
        ax.set_yticks(range(0, 101, 20))
        ax.set_xlim(-0.56, len(series) - 0.44)
        ax.grid(axis="y", color="#DCE1E5", linewidth=0.75)
        ax.set_xticks(x, [t for t, k in series], fontsize=12)
        ax.tick_params(axis="x", length=0, pad=8)
        for j, data in enumerate(ci):
            center = x + (j - 0.5) * 0.37
            values = np.asarray(
                [
                    [float(data[k][f]) for f in ("recall10", "lo", "hi")]
                    for t, k in series
                ]
            )
            y, lo, hi = values.T
            ax.bar(center, y, 0.336, color=COLORS[j], zorder=2)
            ax.errorbar(
                center,
                y,
                yerr=np.stack([y - lo, hi - y]),
                fmt="none",
                ecolor="#162635",
                elinewidth=1.1,
                capsize=3.1,
                capthick=1.1,
                zorder=3,
            )
            for ix, v, h in zip(center, y, hi):
                ax.text(
                    ix, h + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=11.9
                )
    axes[0].set_ylabel("Macro recall at 10 (%)", fontsize=14, labelpad=7)
    fig.text(
        0.066,
        0.017,
        "Bars show five-task means with 95% bootstrap intervals. Panel B can return nearly 1,000 distinct token IDs per prompt.",
        fontsize=11.5,
        color="#465463",
    )
    save(fig, "readout-comparison")


def budget():
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.85), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.986, top=0.83, bottom=0.262, wspace=0.095)
    series = [
        ("J++ current token", "jpp.current.plain", "#717883", "o"),
        ("Prefix search", "jpp.final.strict", "#066F94", "o"),
        ("Seven + context", "jpp.centroid.seven", "#BB7428", "s"),
        ("Same-layer lookback", "jpp.simple.time.context", "#087A67", "^"),
        ("Learned ranker", "jpp.ranker.form_word", "#7D4A9A", "D"),
    ]
    for j, (ax, m) in enumerate(zip(axes, MODELS)):
        data = {
            (r["method"], int(r["list_cap"])): r
            for r in rows(m, "scores")
            if r["task"] == "macro" and r["subset"] == "all"
        }
        ax.set_title(LABELS[j], loc="left", fontsize=15, pad=9)
        ax.set_xlim(-15, 1035)
        ax.set_ylim(36, 99)
        ax.set_xticks([0, 200, 400, 600, 800, 1000])
        ax.grid(axis="y", color="#E2E6EA", linewidth=0.8)
        ax.set_xlabel("Mean distinct token IDs returned", fontsize=12.5, labelpad=6)
        for idx, (label, key, color, marker) in enumerate(series):
            points = [data[key, n] for n in [7, 20, 50, 100]]
            x = [float(p["mean_distinct"]) for p in points]
            y = [float(p["recall10"]) for p in points]
            ax.plot(
                x,
                y,
                color=color,
                linewidth=1.8,
                linestyle="-" if idx < 2 else "--",
                label=label,
                marker=marker,
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=0.65,
            )
    axes[0].set_ylabel("Macro recall at 10 (%)", fontsize=13.5)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.012),
        frameon=False,
        ncol=5,
        fontsize=11.7,
        handlelength=1.8,
        columnspacing=1.2,
    )
    fig.text(
        0.076,
        0.048,
        "Markers show the first 7, 20, 50 and 100 lists, capped by the available layers. Dashed lines use word deduplication.",
        fontsize=11.5,
        color="#465463",
    )
    save(fig, "candidate-breadth")


if __name__ == "__main__":
    main()
    budget()

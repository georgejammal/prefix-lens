"""Draw the README chart from the same CSV used by the unit tests."""

import csv
from pathlib import Path

from matplotlib import pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"
MODELS = {"olmo": "OLMo 3 7B Instruct", "qwen": "Qwen3.6-27B", "gemma": "Gemma 4 31B"}
COLORS = {"J++": "#64869e", "Prefix Lens": "#7315ce"}


def chart():
    with (RESULTS / "recall.csv").open() as s:
        data = {(r["model"], r["reader"]): r for r in csv.DictReader(s)}

    plt.rcParams.update({"svg.hashsalt": "prefix-lens", "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(11.6, 4.8))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.795, bottom=0.205)
    ink, grey = "#17243d", "#53637b"
    fig.text(0.022, 0.896, "Macro Recall@10 (%)", color=ink, fontsize=17, weight="bold")
    ax.set(xlim=(-0.5, 2.5), ylim=(0, 100), xticks=[], yticks=range(0, 101, 20))
    ax.grid(axis="y", color="#dfe5ed", linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelcolor=grey, labelsize=11, pad=8)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#79869b")

    for ix, (method, color) in enumerate(COLORS.items()):
        xs = [j + (ix - 0.5) * 0.305 for j in range(3)]
        ys = [float(data[m, method]["macro"]) for m in MODELS]
        label = "J++ (all layers)" if method == "J++" else method
        bars = ax.bar(xs, ys, width=0.262, label=label, color=color)
        ax.bar_label(
            bars,
            fmt="%.2f",
            padding=4,
            weight="bold",
            fontsize=13,
            color=ink if method == "J++" else "#5911aa",
        )
    for x, (model, name) in enumerate(MODELS.items()):
        row = data[model, "Prefix Lens"]
        assert row["projections"] == data[model, "J++"]["projections"]
        ax.text(
            x,
            -9.5,
            name,
            weight="bold",
            color=ink,
            fontsize=13.5,
            ha="center",
            va="center",
        )
        ax.text(
            x,
            -20.5,
            f"{row['projections']} projections per method",
            color=grey,
            fontsize=10.5,
            ha="center",
            va="center",
        )
    fig.legend(
        loc="upper right",
        bbox_to_anchor=(0.992, 0.994),
        ncols=2,
        frameon=False,
        labelcolor=ink,
        fontsize=13,
        handlelength=1.25,
        handleheight=1.1,
        columnspacing=1.4,
    )
    return fig


if __name__ == "__main__":
    path = RESULTS / "recall.svg"
    chart().savefig(
        path,
        metadata={"Date": None, "Title": "Prefix Lens and all-layer J++ on five tasks"},
    )
    # Normalize the spaces emitted at wrapped paths for stable Git diffs.
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )

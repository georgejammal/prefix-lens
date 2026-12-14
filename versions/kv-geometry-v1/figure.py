"""Publication figures from the paired main benchmark, with no swap measurements."""

import csv
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / HERE.name
DATA = {
    (r["model"], r["method"]): r for r in csv.DictReader((OUT / "macro.csv").open())
}
MODELS = {"qwen": ("Qwen3.6-27B", "#036E9E"), "olmo": ("OLMo 3 7B Instruct", "#C16C0B")}
plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 11,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": "#20252B",
        "axes.labelcolor": "#20252B",
        "axes.edgecolor": "#68717B",
        "xtick.color": "#20252B",
        "ytick.color": "#20252B",
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "mathtext.fontset": "dejavuserif",
    }
)
families = [
    (
        "Layer relative to the current state",
        [
            ("native", "Original Prefix Lens"),
            ("kv_same_as_i", "Same layer as the hidden state"),
            ("kv_below_i", "Lower layer"),
            ("kv_above_i", "Higher layer"),
            ("nearest_below_i", "Nearest lower layer"),
            ("nearest_above_i", "Nearest higher layer"),
        ],
    ),
    (
        "Key and value positions",
        [
            ("different_tokens", "Two different earlier tokens"),
            ("k_earlier_by_one", "Key one token before value"),
            ("v_earlier_by_one", "Value one token before key"),
            ("current_k", "Current key, earlier value"),
            ("current_v", "Earlier key, current value"),
            ("both_current", "Both at the current token"),
            ("include_current", "Same token, current allowed"),
        ],
    ),
    (
        "Layer relative to the query",
        [
            ("native_interior", "Original, interior query layers"),
            ("k_prev", "Key one layer lower"),
            ("k_next", "Key one layer higher"),
            ("v_prev", "Value one layer lower"),
            ("v_next", "Value one layer higher"),
            ("kv_prev", "Both one layer lower"),
            ("kv_next", "Both one layer higher"),
            ("random_k", "Random other key layer"),
            ("random_v", "Random other value layer"),
            ("k_prev_v_next", "Key lower, value higher"),
            ("k_next_v_prev", "Key higher, value lower"),
            ("distant_k_lower", "Key below, value above, any distance"),
            ("distant_v_lower", "Value below, key above, any distance"),
        ],
    ),
    (
        "Different layers and positions",
        [
            ("k_prev_v_next_different_tokens", "Key lower, value higher"),
            ("k_next_v_prev_different_tokens", "Key higher, value lower"),
            ("k_prev_v_next_current_k", "Current lower key, earlier higher value"),
            ("k_prev_v_next_current_v", "Earlier lower key, current higher value"),
            ("k_next_v_prev_current_k", "Current higher key, earlier lower value"),
            ("k_next_v_prev_current_v", "Earlier higher key, current lower value"),
            ("random_k_different_tokens", "Random other key layer"),
            ("random_v_different_tokens", "Random other value layer"),
            (
                "distant_k_lower_different_tokens",
                "Key below, value above, any distance",
            ),
            (
                "distant_v_lower_different_tokens",
                "Value below, key above, any distance",
            ),
        ],
    ),
    (
        "Current token, split across layers",
        [
            ("both_current_k_prev_v_next", "Key lower, value higher"),
            ("both_current_k_next_v_prev", "Key higher, value lower"),
            ("both_current_distant_k_lower", "Key below, value above, any distance"),
            ("both_current_distant_v_lower", "Value below, key above, any distance"),
        ],
    ),
    (
        "Query at the hidden layer, two earlier tokens",
        [
            ("i_query_different_tokens", "Key and value at the query layer"),
            ("i_query_k_prev_v_next", "Key lower, value higher"),
            ("i_query_k_next_v_prev", "Key higher, value lower"),
        ],
    ),
]
labels = {m: l for group, rows in families for m, l in rows}
assert set(labels) == {m for model, m in DATA} and len(labels) == 43


def pair(model, m, field="recall10"):
    return float(DATA[model, m][field])


def export(fig, name):
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight", pad_inches=0.12)
    fig.savefig(OUT / (name + ".png"), dpi=190, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def selected():
    methods = [
        ("native", "Prefix Lens\n(original)"),
        ("kv_same_as_i", "Same as\nhidden"),
        ("kv_below_i", "Below\nhidden"),
        ("kv_above_i", "Above\nhidden"),
        ("different_tokens", "Two earlier\ntokens"),
        ("k_prev_v_next_different_tokens", "K lower\nV higher"),
        ("k_next_v_prev_different_tokens", "K higher\nV lower"),
        ("both_current", "Current\ntoken"),
        ("random_k", "Other key\nlayer"),
        ("random_k_different_tokens", "Other K +\nsplit tokens"),
    ]
    x = np.arange(len(methods))
    fig, ax = plt.subplots(figsize=(14.4, 4.9))
    for s, (model, (name, color)) in enumerate(MODELS.items()):
        y = np.array([pair(model, k) for k, l in methods])
        limits = np.array(
            [
                [pair(model, k, f) for k, l in methods]
                for f in ["recall_low", "recall_high"]
            ]
        )
        a = x + (2 * s - 1) * 0.196
        ax.bar(a, y, width=0.365, color=color, label=name)
        ax.errorbar(
            a, y, yerr=abs(limits - y), color="#232323", fmt="none", capsize=3, lw=1.1
        )
        for pos, val, hi in zip(a, y, limits[1]):
            ax.text(pos, hi + 1.3, f"{val:.1f}", ha="center", fontsize=9.8)
    ax.set_ylim(0, 102)
    ax.set_xlim(-0.6, len(x) - 0.4)
    ax.set_ylabel("Recall@10 (%)", fontsize=13)
    ax.set_xticks(x, [l for _, l in methods])
    ax.yaxis.set_major_locator(MultipleLocator(20))
    ax.yaxis.grid(True, color="#DADBDD")
    ax.tick_params(axis="x", length=0, pad=8)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        fontsize=12,
    )
    export(fig, "kv-comparison")


def full():
    fig, axs = plt.subplots(1, 2, figsize=(11, 15.8), sharey=True)
    fig.subplots_adjust(left=0.43, right=0.95, wspace=0.35, top=0.94, bottom=0.05)
    xmin = min(pair(m, k, "delta_low") for m, k in DATA)
    xmax = max(pair(m, k, "delta_high") for m, k in DATA)
    for ax, (model, (name, color)) in zip(axs, MODELS.items()):
        ax.set_title(name, weight="bold", pad=12, fontsize=13, color=color)
        ax.set_xlim(5 * np.floor(xmin / 5), max(6, 5 * np.ceil(xmax / 5)))
        ax.set_yticks([])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(10 if xmin < -32 else 5))
        ax.grid(axis="x", color="#E4E7E9", lw=0.8)
        ax.axvline(0, color="#40464D", lw=0.9)
        ax.set_xlabel("Change in percentage points", fontsize=10, labelpad=9)
        row = 0
        for title, items in families:
            ax.axhspan(row - 0.55, row + 0.54, color="#ECF0F4", zorder=1)
            if model == "qwen":
                ax.text(
                    -0.05,
                    row,
                    title,
                    weight="bold",
                    ha="right",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=10.6,
                )
            ax.text(
                1.05,
                row,
                "R@10",
                weight="bold",
                fontsize=9.5,
                ha="left",
                va="center",
                transform=ax.get_yaxis_transform(),
            )
            row += 1.16
            for k, label in items:
                v = pair(model, k, "delta_pp")
                ax.plot(
                    [pair(model, k, "delta_low"), pair(model, k, "delta_high")],
                    [row, row],
                    lw=1.25,
                    color=color,
                )
                ax.scatter([v], [row], s=23, color=color, zorder=3)
                if model == "qwen":
                    ax.text(
                        -0.05,
                        row,
                        label,
                        ha="right",
                        va="center",
                        transform=ax.get_yaxis_transform(),
                        fontsize=10.3,
                    )
                ax.text(
                    1.05,
                    row,
                    f"{pair(model, k):.2f}",
                    ha="left",
                    va="center",
                    transform=ax.get_yaxis_transform(),
                    fontsize=10.1,
                    color=color if v > 0 else "#20252B",
                    weight="bold" if v > 0 else "normal",
                )
                row += 1
            row += 0.24
        ax.set_ylim(row - 0.5, -0.7)
    export(fig, "kv-all")


if __name__ == "__main__":
    selected()
    full()

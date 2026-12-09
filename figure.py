"""Build Figure 1 and its source data from the released per-target ranks."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def summarize(ranks):
    keys = ["model", "task", "item"]
    if ranks.duplicated(keys + ["target"]).any():
        raise ValueError("Duplicate target in rank table")
    methods = ranks.columns.drop(keys + ["target"])
    hits = ranks[keys].join(ranks[methods].le(10))
    return hits.groupby(keys)[methods].mean()


def plot(items, output):
    output.mkdir(exist_ok=True, parents=True)
    methods = ["baseline", "current", "near", "prefix"]
    labels = [
        "J++\ncurrent state",
        "Current-token\nlayer mixtures",
        "Current + past\nup to 4 tokens",
        "Prefix Lens\nfull prefix",
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.65), layout="constrained")
    x = np.arange(len(methods))
    records = []
    for offset, (kind, name, color) in enumerate(
        [("qwen", "Qwen3.6-27B", "#0072B2"), ("olmo", "OLMo-3-7B-Instruct", "#D78000")]
    ):
        data = items.loc[kind, methods]
        tasks = list(data.groupby(level="task"))
        mean = data.groupby(level="task").mean().mean().to_numpy() * 100
        # Paired prompt resampling within task preserves target and method dependence.
        rng = np.random.default_rng(1729)
        boot = np.zeros((10000, len(methods)))
        for _, frame in tasks:
            arr = frame.to_numpy()
            ix = rng.integers(len(arr), size=(len(boot), len(arr)))
            boot += arr[ix].mean(axis=1) * 100 / len(tasks)
        low, high = np.quantile(boot, [0.025, 0.975], axis=0)
        positions = x + (offset - 0.5) * 0.35
        ax.bar(positions, mean, width=0.32, label=name, color=color, zorder=2)
        ax.errorbar(
            positions,
            mean,
            yerr=[mean - low, high - mean],
            fmt="none",
            ecolor="black",
            lw=1,
            capsize=3,
            zorder=3,
        )
        for pos, val, upper in zip(positions, mean, high):
            ax.text(
                pos, upper + 1.2, f"{val:.1f}", ha="center", va="bottom", fontsize=10
            )
        records.extend(zip([kind] * len(methods), methods, mean, low, high))
    ax.set(
        ylim=(0, 100),
        ylabel="Recall@10 (%)",
        xticks=x,
        xticklabels=labels,
        yticks=np.arange(0, 101, 10),
    )
    ax.grid(axis="y", color="#dddddd", lw=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999999")
    ax.tick_params(length=3, color="#888888")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fig.savefig(output / "figure1.png", dpi=220)
    plt.close(fig)
    pd.DataFrame(
        records, columns=["model", "method", "macro_pct", "ci_low", "ci_high"]
    ).to_csv(output / "figure1.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranks", type=Path, default=Path("results/target-ranks.csv"))
    parser.add_argument("--output", type=Path, default=Path("figures"))
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "serif", "font.size": 12})
    plot(summarize(pd.read_csv(args.ranks)), args.output)

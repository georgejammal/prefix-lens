"""Prompt-paired intervals for the two different seven-state controls."""

import numpy as np
from plots import plt, save, COLORS, MODELS, LABELS
from audit import OUT
from metrics import write
from report import TASKS, TITLES
from matplotlib.lines import Line2D


def main():
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.45), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.98, top=0.785, bottom=0.2, wspace=0.15)
    rows = []
    for ax, (title, k, ref, xlim) in zip(
        axes,
        [
            (
                "A   Unchanged top-ten lists",
                "jpp.final.strict",
                "jpp.seven.plain",
                (-10, 65),
            ),
            (
                "B   Same learned ranking and deduplication",
                "jpp.ranker.form_word",
                "jpp.fusion.seven.learned",
                (-10, 40),
            ),
        ],
    ):
        ax.axvline(0, color="#5D6875", linewidth=1)
        ax.set_title(title, loc="left", fontsize=14, pad=11)
        ax.set_xlim(*xlim)
        ax.set_yticks(np.arange(5), TITLES)
        ax.set_ylim(4.55, -0.55)
        ax.tick_params(axis="y", length=0, pad=7)
        ax.grid(axis="x", color="#E1E6EA", linewidth=0.7)
        ax.set_xlabel(
            "Gain over seven current states (percentage points)",
            fontsize=12,
            labelpad=6,
        )
        for i, m in enumerate(MODELS):
            a = np.load(OUT / m / "metrics.npz")
            idx = a["names"].tolist()
            h = (a["first"][:, :, 2] > 0).astype(float)
            group = a["groups"]
            tasks = a["tasks"]
            delta = (h[:, idx.index(k)] - h[:, idx.index(ref)]) * 100
            per = np.bincount(group, weights=delta) / np.bincount(group)
            rng = np.random.default_rng(871)
            for j, task in enumerate(TASKS):
                diff = per[tasks == task]
                n = len(diff)
                est = diff.mean()
                low, high = np.percentile(
                    rng.choice(diff, (10000, n), replace=True).mean(1), [2.5, 97.5]
                )
                row = j + (i - 0.5) * 0.32
                ax.plot([low, high], [row, row], color=COLORS[i], lw=1.6)
                ax.scatter(
                    [est],
                    [row],
                    facecolor=COLORS[i],
                    edgecolor="white",
                    lw=0.65,
                    s=53,
                    zorder=5,
                    marker=["o", "D"][i],
                )
                rows.append(
                    dict(
                        model=m,
                        method=k,
                        reference=ref,
                        task=task,
                        prompts=n,
                        gain_pp=round(est, 4),
                        lo=round(low, 4),
                        hi=round(high, 4),
                    )
                )
    fig.legend(
        handles=[
            Line2D([0], [0], marker=s, color=c, label=l, markersize=6.5)
            for s, c, l in zip(["o", "D"], COLORS, LABELS)
        ],
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.55, 1.01),
    )
    fig.text(
        0.13,
        0.016,
        "Points show the gain from prefix search. Lines show paired 95% bootstrap intervals. The panels use different horizontal scales.",
        fontsize=11,
        color="#465463",
    )
    save(fig, "task-gains")
    write(OUT / "task-gains.csv", rows)


if __name__ == "__main__":
    main()

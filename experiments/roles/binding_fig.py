"""Compare two candidate countries with their alignment to the cities hidden."""

from art import *
import pandas as pd
from matplotlib.lines import Line2D


def chart():
    data = pd.read_csv(TAB / "binding.csv")
    f, axes = plt.subplots(
        1,
        2,
        figsize=(12, 6.35),
        gridspec_kw=dict(left=0.219, right=0.974, top=0.716, bottom=0.231, wspace=0.15),
    )
    heading(
        f,
        "Which country supplied the grant or laptop?",
        "Two alphabetized country options. The readout must infer which one goes with each city. No question enters the model.",
    )
    for i, (ax, title) in enumerate(
        zip(axes, ["A   One event at a time", "B   Both directions correct"])
    ):
        panel(ax, title)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=LINE, lw=0.7)
        if not i:
            ax.axvline(50, c=GREY, ls="--", lw=1)
        for k, (condition, label) in enumerate(
            [
                ("direct", "Direct country scores"),
                ("two stage logits", "Two steps, scores only"),
                ("joint text", "Two steps, text roles"),
                ("permuted", "Shuffled attention"),
                ("joint", "Two steps, attention"),
            ]
        ):
            for m, (name, col, mkr) in enumerate(
                zip(names, [TEAL, PURPLE, ORANGE], ["o", "D", "s"])
            ):
                key = condition + (" strict" if i else "")
                row = data[
                    (data.model == name)
                    & (data.group == "transfer")
                    & (data.lens == "prefix")
                    & (data.condition == key)
                ].iloc[0]
                ypos = k + (m - 1) * 0.223
                ax.plot([row.lo, row.hi], [ypos, ypos], color=col, lw=1.6)
                ax.scatter(
                    row.value,
                    ypos,
                    marker=mkr,
                    s=27 if k < 4 else 40,
                    ec="white",
                    lw=0.6,
                    c=col,
                    zorder=3,
                )
                if k == 4:
                    ax.text(
                        row.hi + 1.2,
                        ypos,
                        f"{row.value:.1f}",
                        color=col,
                        va="center",
                        weight="bold",
                        size=8.4,
                    )
        ax.axhspan(3.55, 4.54, fc=PALE, zorder=0)
        upper = max(
            70,
            int(
                np.ceil(
                    (
                        data[
                            (data.lens == "prefix")
                            & (data.group == "transfer")
                            & (
                                data.condition.isin(
                                    [
                                        u + (" strict" if i else "")
                                        for u in [
                                            "direct",
                                            "two stage logits",
                                            "joint text",
                                            "permuted",
                                            "joint",
                                        ]
                                    ]
                                )
                            )
                        ].hi.max()
                        + 8
                    )
                    / 10
                )
                * 10
            ),
        )
        lo = 30 if i == 0 else 0
        ax.set_xlim(lo, upper)
        ax.set_xticks(
            np.arange(lo, upper + 1, 10),
            [str(j) + "%" for j in np.arange(lo, upper + 1, 10)],
            size=8.9,
        )
        ax.set_ylim(4.52, -0.53)
        ax.set_yticks(
            range(5),
            [
                "Direct country scores",
                "Two steps, scores only",
                "Two steps, text roles",
                "Shuffled attention",
                "Two steps, attention",
            ]
            if not i
            else [],
            size=9.5,
        )
        if not i:
            ax.get_yticklabels()[-1].set_weight("bold")
    f.legend(
        handles=[
            Line2D([], [], marker=mk, color=col, ms=6, lw=0, label=label)
            for mk, col, label in zip("oDs", [TEAL, PURPLE, ORANGE], names.values())
        ],
        bbox_to_anchor=(0.51, 0.836),
        loc="center",
        frameon=False,
        ncol=3,
        fontsize=9.6,
        handlelength=1.1,
        columnspacing=2.7,
    )
    f.text(
        0.018,
        0.046,
        "All methods receive the same two Prefix Lens scores per list. The two-step methods first match country names to city positions, then\nidentify the source. The shuffle averages both assignments of attention scores within a reversal. Bars show 95% pair bootstrap intervals.\nThere are 528 events and 264 reversals. Strict success has no single chance rate if the decisions are correlated.",
        color=TEXT,
        size=9.3,
        linespacing=1.46,
    )
    save(f, "11-country-binding")


if __name__ == "__main__":
    chart()

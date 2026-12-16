"""Reanalyse the historical OLMo cue transfer and the separate 66-pair actor swap."""

import pandas as pd
import numpy as np
from art import *
from scipy.stats import spearmanr

folder = OUT / "controls"
folder.mkdir(exist_ok=True)


def reduced(file, basename, subset):
    dest = folder / basename
    if not dest.exists():
        df = pd.read_csv(OUT.parent / file)
        subset(df).to_csv(dest, index=False)
    return pd.read_csv(dest)


def natural(d):
    return d[
        (d.condition == "natural")
        & (~d.name.isin(["cairo", "moscow", "beijing", "tokyo"]))
    ]


def refresh():
    h = reduced(
        "context-components-v1/olmo-heads.csv",
        "olmo-city-heads.csv",
        lambda d: natural(d)[["name", "donor", "layer", "head", "cue", "effect"]],
    )
    d = reduced(
        "context-components-v1/olmo-interventions.csv",
        "olmo-city-interventions.csv",
        lambda d: natural(d)[
            lambda t: (
                t.patch.isin(
                    [
                        "cairo_keep_8",
                        "cairo_drop_8",
                        "cue_keep_8",
                        "delta_keep_8",
                        "tv_keep_8",
                    ]
                )
                | t.patch.str.startswith("random8_")
            )
        ],
    )
    e = reduced(
        "implicit-report/event_trials.csv", "original-event-trials.csv", lambda d: d
    )
    assert len(h) == 10240 and h.name.nunique() == 10
    a = h.groupby(["layer", "head"])[["cue", "effect"]].mean()
    a.to_csv(TAB / "old-olmo-1024.csv")
    rho = spearmanr(a.cue, a.effect).statistic
    print("Spearman", rho)
    d["policy"] = d.patch.where(~d.patch.str.startswith("random8_"), "random")
    d["flip"] = d.new == 1
    m = d.groupby("policy").flip.agg(["sum", "size", "mean"])
    m.to_csv(TAB / "old-olmo-transfer.csv")
    print(m)
    f, axes = plt.subplots(
        1,
        2,
        figsize=(11.8, 5.45),
        gridspec_kw=dict(
            left=0.085,
            right=0.965,
            top=0.736,
            bottom=0.21,
            wspace=0.62,
            width_ratios=[1.13, 0.87],
        ),
    )
    heading(
        f,
        "A head can attend strongly to a city yet barely change the answer",
        "OLMo 3 7B  /  City → country → language  /  Five held-out city pairs, tested in both directions",
    )
    ax, bx = axes
    panel(ax, "A   Single-head transfers")
    ygrid(ax)
    ax.scatter(a.cue * 100, a.effect, color=GREY, alpha=0.47, s=14, lw=0, clip_on=False)
    ax.axhline(0, color=GREY, lw=0.9, zorder=0)
    ax.set(
        xlim=(-2, 87),
        ylim=(-0.85, 3.75),
        xlabel="Mean attention to the city",
        ylabel="Change in answer logit gap",
    )
    ax.set_xticks([0, 20, 40, 60, 80], [f"{t}%" for t in (0, 20, 40, 60, 80)])
    ax.set_yticks([0, 1, 2, 3])
    for (l, h), color, dx, dy, align in [
        ((21, 18), PURPLE, 7, 0, "left"),
        ((14, 9), ORANGE, -6, 16, "right"),
        ((25, 3), PURPLE, -8, 5, "right"),
    ]:
        p = a.loc[l, h]
        ax.scatter(p.cue * 100, p.effect, c=color, s=43, zorder=4, ec="white", lw=0.7)
        ax.annotate(
            f"L{l} H{h}",
            (p.cue * 100, p.effect),
            xytext=(dx, dy),
            textcoords="offset points",
            color=color,
            fontsize=9,
            weight="bold",
            ha=align,
            va="center",
        )
    ax.text(
        0.038,
        0.866,
        f"1,024 heads\nSpearman ρ = {rho:.3f}",
        transform=ax.transAxes,
        color=TEXT,
        linespacing=1.45,
        fontsize=9.2,
    )
    panel(bx, "B   Replacement ranked first")
    methods = [
        "cairo_keep_8",
        "delta_keep_8",
        "cue_keep_8",
        "tv_keep_8",
        "random",
        "cairo_drop_8",
    ]
    labels = [
        "Effect on dev pair",
        "Head output change",
        "City attention",
        "Attention change",
        "Random heads",
        "All except dev eight",
    ]
    for i, (r, color) in enumerate(
        zip(methods, [PURPLE, GREY, ORANGE, GREY, GREY, TEAL])
    ):
        count, n, rate = m.loc[r]
        bx.barh(i, 1, color=PALE, height=0.54)
        bx.barh(i, rate, color=color, height=0.54)
        bx.text(
            1.035, i, f"{int(count)}/{int(n)}", va="center", weight="bold", fontsize=9.6
        )
    bx.set(
        yticks=range(6),
        yticklabels=labels,
        ylim=(5.58, -0.58),
        xlim=(0, 1.24),
        xticks=[0, 0.5, 1],
        xticklabels=["0%", "50%", "100%"],
    )
    bx.spines["bottom"].set_visible(False)
    f.text(
        0.02,
        0.035,
        "Each point averages ten transfer directions. Positive shifts favor the donor language. Panel B swaps eight heads except in the last row.\nThe first row uses heads chosen on Cairo and Moscow. Random selection uses ten draws per direction. This is a separate pilot.",
        fontsize=9.3,
        linespacing=1.48,
        color=TEXT,
    )
    save(f, "04-city-transfer")
    # Paired baseline slots only. The controls use the previous action-clause interventions.
    df = e[e.preferred == 1].copy()
    tab = df.groupby(["model", "arm"]).agg(
        wins=("joint_relative", "sum"),
        n=("joint_relative", "size"),
        delta=("delta", "mean"),
        pairs=("case", "nunique"),
    )
    tab.to_csv(TAB / "old-event-swaps.csv")
    f, axes = plt.subplots(
        1,
        3,
        figsize=(11.8, 4.95),
        gridspec_kw=dict(left=0.176, right=0.976, top=0.71, bottom=0.24, wspace=0.2),
    )
    heading(
        f,
        "Do the edited states reverse both role answers?",
        "Earlier event-swap control  /  Country preferences must reverse for both the actor and the recipient",
    )
    arms = ["order_early", "control_early", "end_early", "heads", "matched"]
    for n, (mname, ax) in enumerate(zip(names, axes)):
        panel(ax, names[mname])
        for i, key in enumerate(arms):
            wins, total, delta, groups = tab.loc[mname, key]
            ax.barh(i, 1, color=PALE, height=0.52)
            ax.barh(
                i, wins / total, color=[TEAL, GREY, GREY, PURPLE, GREY][i], height=0.52
            )
            ax.text(
                1.32,
                i,
                f"{int(wins)}/{int(total)}",
                va="center",
                ha="right",
                weight="bold",
                fontsize=9.5,
                color=INK if key != "heads" else PURPLE,
            )
        ax.set(
            ylim=(4.56, -0.56),
            xlim=(0, 1.36),
            xticks=[0, 0.5, 1],
            xticklabels=["0%", "50%", "100%"],
            yticks=range(5),
        )
        ax.set_yticklabels(
            [
                "Early order words",
                "Early other words",
                "Early final period",
                "Prefix heads",
                "Matched heads",
            ]
            if n == 0
            else []
        )
        ax.spines["bottom"].set_visible(False)
    f.text(
        0.02,
        0.055,
        "Only pairs with correct preferences on all four clean questions enter. Each eligible pair contributes two directions.\nThe frozen Prefix heads came from concept recovery. These edits cover the action clause and precede both questions.",
        color=TEXT,
        fontsize=9.3,
        linespacing=1.42,
    )
    save(f, "05-event-swap")


if __name__ == "__main__":
    refresh()

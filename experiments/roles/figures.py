"""Three-model comparisons with paired uncertainty and a separate intervention figure."""

from art import *
import pandas as pd
from matplotlib.lines import Line2D


def scores(group, k):
    return pd.read_csv(TAB / f"{k}-{group}-compare.csv").set_index(["method", "metric"])


def headline():
    f, axes = plt.subplots(
        1,
        2,
        figsize=(12, 6.15),
        gridspec_kw=dict(left=0.232, right=0.958, top=0.753, bottom=0.218, wspace=0.23),
    )
    heading(
        f,
        "Can attention identify who acts or gives?",
        "Each model sees the same 528 events per test. The two cities imply the countries. A correct decision selects the source city.",
    )
    methods = ["JPP", "Prefix", "BestRelative", "Trigram", "Question single"]
    labs = [
        "J++ country scores",
        "Prefix country scores",
        "Relative city attention",
        "Text trigrams",
        "One attention head",
    ]
    y = [0, 1, 2, 3, 4.66]
    for i, (ax, group, title) in enumerate(
        zip(
            axes,
            ["main", "transfer"],
            ["A   Active and passive voice", "B   Same subject, opposite verb"],
        )
    ):
        panel(ax, title)
        ax.set_axisbelow(True)
        ax.axvline(50, c=GREY, lw=1.1, ls=(0, (3, 3)))
        ax.axhspan(3.99, 5.22, fc=PALE, zorder=0)
        ax.grid(axis="x", color=LINE, lw=0.6)
        for j, (key, col, mrk) in enumerate(
            zip(names, [TEAL, PURPLE, ORANGE], ["o", "D", "s"])
        ):
            df = scores(group, key)
            for k, (m, pos) in enumerate(zip(methods, y)):
                r = df.loc[m, "single"]
                yy = pos + (j - 1) * 0.235
                ax.plot(
                    [r.lo, r.hi],
                    [yy, yy],
                    lw=1.65,
                    color=col,
                    zorder=2,
                    solid_capstyle="round",
                )
                ax.scatter(
                    r.value, yy, s=32, c=col, marker=mrk, ec="white", lw=0.6, zorder=4
                )
                if m in ["BestRelative", "Question single"]:
                    ax.text(
                        min(103, r.hi + 1.15),
                        yy,
                        f"{r.value:.1f}",
                        color=col,
                        va="center",
                        ha="left",
                        fontsize=8.4,
                        weight="bold",
                    )
        ax.set(
            xlim=(32, 111),
            ylim=(5.2, -0.57),
            xticks=[40, 50, 60, 70, 80, 90, 100],
            xticklabels=[str(n) + "%" for n in range(40, 101, 10)],
        )
        ax.set_yticks(y, labs if i == 0 else [], size=9.8)
        ax.tick_params(axis="x", labelsize=9)
        if i == 0:
            for j in (2, 4):
                ax.get_yticklabels()[j].set_weight("bold")
            ax.text(
                -0.56,
                1.025,
                "BEFORE QUESTIONS",
                transform=ax.transAxes,
                weight="bold",
                fontsize=8.5,
                color=TEXT,
            )
            ax.text(
                -0.56,
                0.224,
                "TWO QUESTIONS",
                transform=ax.transAxes,
                weight="bold",
                fontsize=8.5,
                color=TEXT,
            )
    f.legend(
        handles=[
            Line2D([], [], marker=mk, color=col, ms=6, lw=0, label=label)
            for mk, col, label in zip("oDs", [TEAL, PURPLE, ORANGE], names.values())
        ],
        bbox_to_anchor=(0.51, 0.872),
        loc="center",
        frameon=False,
        ncol=3,
        fontsize=9.6,
        handlelength=1.1,
        columnspacing=2.7,
    )
    f.text(
        0.02,
        0.046,
        "The first three rows use equally many features per model and the same linear classifier. Relative attention uses annotated city spans.\nThe shaded row compares two follow-up questions. Bars show 95% intervals from resampling 66 country pairs. Chance is 50%.",
        color=TEXT,
        size=9.4,
        linespacing=1.5,
    )
    save(f, "01-role-accuracy")


def availability():
    f, axes = plt.subplots(
        1,
        3,
        figsize=(11.8, 5.0),
        gridspec_kw=dict(top=0.70, bottom=0.234, left=0.08, right=0.985, wspace=0.19),
    )
    heading(
        f,
        "Finding the countries and assigning their roles are different tests",
        "All scores use the event period before either question. The two names are absent from the text.",
    )
    for i, (key, ax) in enumerate(zip(names, axes)):
        df = pd.read_csv(TAB / f"{key}-metrics.csv").set_index(["method", "metric"])
        c = scores("main", key)
        ygrid(ax)
        panel(ax, names[key])
        for j, method in enumerate(["J++", "Prefix"]):
            a = df.loc[method, "both_top10"]
            b = c.loc["JPP" if not j else method, "single"]
            for l, row in enumerate([a, b]):
                x = l + 0.37 * (j - 0.5)
                ax.bar(x, row.value, 0.33, color=[GREY, PURPLE][j], zorder=2)
                ax.errorbar(
                    x,
                    row.value,
                    yerr=[[row.value - row.lo], [row.hi - row.value]],
                    fmt="none",
                    color=INK,
                    capsize=3,
                    lw=1,
                    zorder=3,
                )
                ax.text(
                    x,
                    row.hi + 2.7,
                    f"{row.value:.1f}",
                    ha="center",
                    weight="bold",
                    size=9.3,
                )
        ax.set(xlim=(-0.48, 1.48), ylim=(0, 111))
        ax.set_yticks(
            [0, 25, 50, 75, 100],
            [f"{z}%" for z in [0, 25, 50, 75, 100]] if i == 0 else [],
        )
        ax.set_xticks(
            [0, 1],
            ["Both countries\nin top ten", "Actor from\ncountry scores"],
            size=9.1,
        )
        ax.plot([0.61, 1.39], [50, 50], ls="--", lw=1, color=INK, zorder=4)
    f.legend(
        handles=[
            Line2D([], [], marker="s", color=c, lw=0, ms=8, label=t)
            for c, t in [(GREY, "All-layer J++"), (PURPLE, "Prefix Lens")]
        ],
        bbox_to_anchor=(0.51, 0.835),
        loc="center",
        frameon=False,
        ncol=2,
        handlelength=1.2,
    )
    f.text(
        0.021,
        0.035,
        "Left bars require a top-ten hit for each country in any list. Right bars use a linear classifier on the two country scores per list.\nThe dashed line marks 50% chance for the actor task only. Intervals resample the 66 country pairs. The 528 events are shared.",
        color=TEXT,
        size=9.2,
        linespacing=1.48,
    )
    save(f, "06-concepts")


def shift():
    f, axs = plt.subplots(
        1,
        3,
        figsize=(11.8, 5.15),
        gridspec_kw=dict(top=0.71, bottom=0.25, left=0.075, right=0.965, wspace=0.23),
    )
    heading(
        f,
        "Does a role reversal change the decision?",
        "Same subject and cities, different verb. A role reversal requires the correct source in both versions of each event.",
    )
    opts = ["BestRelative", "Question single"]
    for n, (ax, model) in enumerate(zip(axs, names)):
        tbl = scores("transfer", model)
        panel(ax, names[model])
        ygrid(ax)
        for slot, key in enumerate(opts):
            for idx, metric in enumerate(["fixed_subject_shift", "single", "source"]):
                row = tbl.loc[key, metric]
                x = idx + (slot - 0.5) * 0.38
                ax.bar(x, row.value, 0.34, color=[PURPLE, TEAL][slot], zorder=3)
                ax.errorbar(
                    x,
                    row.value,
                    yerr=[[row.value - row.lo], [row.hi - row.value]],
                    fmt="none",
                    color=INK,
                    capsize=2,
                    lw=0.9,
                    zorder=4,
                )
                ax.text(
                    x,
                    row.hi + 2.5,
                    f"{row.value:.0f}",
                    ha="center",
                    size=9.2,
                    weight="bold",
                )
        ax.set(xlim=(-0.48, 2.48), ylim=(0, 112))
        ax.set_yticks(
            [0, 25, 50, 75, 100],
            [f"{z}%" for z in [0, 25, 50, 75, 100]] if n == 0 else [],
        )
        ax.set_xticks(
            [0, 1, 2], ["Right\nshift", "One\nevent", "Both\nevents"], fontsize=9.2
        )
    f.legend(
        handles=[
            Line2D([], [], marker="s", color=c, lw=0, ms=8, label=t)
            for c, t in [
                (PURPLE, "Relative attention, before questions"),
                (TEAL, "One head, contrasting two questions"),
            ]
        ],
        bbox_to_anchor=(0.51, 0.84),
        loc="center",
        frameon=False,
        ncol=2,
        handlelength=1.2,
    )
    f.text(
        0.021,
        0.042,
        "A score can move toward the correct source without crossing the decision threshold. The paired tests use 264 matched reversals.\nThe single-event test uses all 528 prompts. Intervals resample the 66 underlying country pairs.",
        color=TEXT,
        size=9.3,
        linespacing=1.48,
    )
    save(f, "07-reversal")


def causal():
    d = pd.read_csv(TAB / "olmo-intervention.csv").set_index(["test", "arm"])
    f, axs = plt.subplots(
        1,
        2,
        figsize=(11.65, 5.8),
        gridspec_kw=dict(
            top=0.75,
            bottom=0.189,
            left=0.24,
            right=0.966,
            wspace=0.28,
            width_ratios=[1, 0.9],
        ),
    )
    heading(
        f,
        "What changes when OLMo redirects attention between cities?",
        "Opposite verbs provide the donor weights. At each edited head, total city attention stays fixed and the model retains its own values.",
    )
    arms = ["answer", "one", "prefix", "earlier", "city", "matched", "pre", "sham"]
    labels = [
        "Role heads (8)",
        "Top role head (1)",
        "Prefix heads (8)",
        "Event heads (8)",
        "City attention (8)",
        "Layer-matched (8)",
        "Role heads at period",
        "Self donor",
    ]
    ax, bx = axs
    panel(ax, "A   Shift toward opposite country")
    panel(bx, "B   Preference reversals")
    ax.axvline(0, color=GREY, lw=1)
    for i, arm in enumerate(arms):
        c = PURPLE if arm == "answer" else TEAL if arm in ["one", "prefix"] else GREY
        r = d.loc["all_queries", arm]
        ax.plot([r.lo, r.hi], [i, i], color=c, lw=2, solid_capstyle="round")
        ax.scatter(r.value, i, color=c, s=38, ec="white", lw=0.7, zorder=4)
        label = f"{r.value:+.3f}" if abs(r.value) > 0.0005 else "0.000"
        ax.text(0.435, i, label, ha="left", va="center", size=8.6, weight="bold")
        bx.barh(i, r.pct, 0.5, color=c)
        bx.plot([r.pct_lo, r.pct_hi], [i, i], lw=1.15, color=INK)
        bx.annotate(
            f"{int(r.switches)}/{int(r.eligible)}",
            (r.pct_hi, i),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            size=9.3,
            weight="bold",
        )
    ax.set_yticks(range(len(arms)), labels, size=9.7)
    bx.set_yticks([])
    ax.set_ylim(7.6, -0.6)
    bx.set_ylim(7.6, -0.6)
    ax.set_xlim(left=-0.092, right=0.536)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4])
    bx.set_xlim(left=0, right=d.loc["all_queries"].pct_hi.max() * 1.4)
    bx.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=100, decimals=0))
    for chart in axs:
        chart.set_axisbelow(True)
        chart.grid(axis="x", color=LINE, lw=0.65)
    ax.set_xlabel("Mean change in logit gap", size=9.4)
    bx.set_xlabel("Share of initially correct preferences", size=9.4)
    f.text(
        0.021,
        0.034,
        "Panel A covers all 1,056 questions. Panel B requires the other country to score strictly higher after editing. Intervals resample 66 pairs.\nAll edits occur at the question endpoint except the period control. Head selection used 28 separate development pairs.",
        fontsize=9.15,
        linespacing=1.43,
        color=TEXT,
    )
    save(f, "08-olmo-causality")


if __name__ == "__main__":
    import sys

    for fn in sys.argv[1:] or ["headline", "availability", "shift", "causal"]:
        dict(headline=headline, availability=availability, shift=shift, causal=causal)[
            fn
        ]()

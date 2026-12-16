"""Evaluate lexical, layer-matching and numerical sensitivity controls."""

from art import *
from compare import *


def detailed():
    rows = []
    for model in names:
        for grp in ["main", "transfer"]:
            scores = pd.read_csv(TAB / f"{model}-{grp}-scores.csv")
            dataset = (
                prompts[224:]
                if grp == "main"
                else json.loads((HERE / "transfer-prompts.json").read_text())
            )
            for verb in sorted(set(r["verb"] for r in dataset)):
                sub = np.array([r["verb"] == verb for r in dataset])
                expected = np.array([1 - 2 * r["rev"] for r in dataset])[sub]
                for method in [
                    "JPP",
                    "Prefix",
                    "Trigram",
                    "Raw single",
                    "Prefix single",
                    "BestRelative",
                    "Relative",
                    "Question single",
                    "Question",
                    "Model",
                ]:
                    h = (scores[method].values[sub] * expected) > 0
                    rows.append(
                        dict(
                            model=model,
                            test=grp,
                            verb=verb,
                            method=method,
                            n=len(h),
                            hits=h.sum(),
                            pct=h.mean() * 100,
                        )
                    )
    pd.DataFrame(rows).to_csv(TAB / "verbs.csv", index=False)
    edits = pd.read_csv(TAB / "olmo-edit-trials.csv").pivot(
        index=["id", "query"], columns="arm", values="margin"
    )
    shift = edits.subtract(edits.base, axis=0).abs()
    assert shift.sham.max() < 0.25
    print("sham |margin delta| max", shift.sham.max())
    pts = []
    for margin in [0, 0.125, 0.25, 0.5, 1]:
        ok = edits.base > margin
        for col in edits.columns:
            pts.append(
                dict(
                    clearance=margin,
                    arm=col,
                    original=int(ok.sum()),
                    switched=int((ok & (edits[col] < -margin)).sum()),
                )
            )
    pd.DataFrame(pts).to_csv(TAB / "olmo-numerics.csv", index=False)


def randomplot():
    f, axs = plt.subplots(
        1,
        2,
        figsize=(11.8, 5.35),
        gridspec_kw=dict(top=0.7, left=0.16, right=0.976, bottom=0.202, wspace=0.15),
    )
    heading(
        f,
        "Does choosing particular heads help?",
        "Every random draw uses the same number of attention features as the selected set. Each classifier is fitted on the same development events.",
    )
    vals = []
    for n, (ax, g, title) in enumerate(
        zip(
            axs,
            ["main", "transfer"],
            ["A   Active and passive voice", "B   Same subject, opposite verb"],
        )
    ):
        panel(ax, title)
        ax.axvline(50, c=GREY, lw=0.95, ls="--")
        for i, kind in enumerate(names):
            allsets = pd.read_csv(TAB / f"{kind}-{g}-random.csv")
            actual = (
                pd.read_csv(TAB / f"{kind}-{g}-compare.csv")
                .set_index(["method", "metric"])
                .loc[("BestRelative", "single"), "value"]
            )
            for offset, policy, c in [
                (-0.14, "random", GREY),
                (0.14, "same layer", TEAL),
            ]:
                v = allsets[allsets.policy == policy].value.values
                lo, mid, hi = np.quantile(v, [0.025, 0.5, 0.975])
                vals.append(
                    dict(
                        model=kind,
                        group=g,
                        selected=actual,
                        random=policy,
                        lo=lo,
                        median=mid,
                        hi=hi,
                        num_ge=(v >= actual - 1e-7).sum(),
                        draws=len(v),
                    )
                )
                ax.plot(
                    [lo, hi],
                    [i + offset] * 2,
                    lw=3.4,
                    c=c,
                    solid_capstyle="round",
                    alpha=0.84,
                )
                ax.scatter(mid, i + offset, color=c, ec="white", lw=1.1, s=64, zorder=3)
            ax.scatter(
                actual, i, s=68, marker="D", ec="white", lw=0.7, c=PURPLE, zorder=4
            )
        ax.set_xlim(26, 103)
        ax.set_ylim(2.42, -0.42)
        ax.set_yticks(range(3), list(names.values()) if not n else [])
        ax.set_xticks(
            [30, 40, 50, 60, 70, 80, 90, 100],
            [str(k) + "%" for k in range(30, 101, 10)],
        )
        ax.set_axisbelow(True)
        ax.grid(axis="x", c=LINE, lw=0.7)
    f.legend(
        handles=[
            mpl.lines.Line2D([], [], marker=m, color=c, ms=6, lw=0, label=t)
            for m, c, t in [
                ("D", PURPLE, "Selected on development"),
                ("o", GREY, "Random across all layers"),
                ("o", TEAL, "Random within the same layers"),
            ]
        ],
        bbox_to_anchor=(0.51, 0.827),
        loc="center",
        frameon=False,
        ncol=3,
        handlelength=1.3,
        fontsize=9.5,
    )
    f.text(
        0.02,
        0.057,
        "Dots mark median accuracy. Each line spans the central 95% of 250 random head sets. These show variability across head choices.\nThe layer-matched draws preserve the selected number of heads in every layer. Some heads can overlap the selected set.",
        fontsize=9.4,
        color=TEXT,
        linespacing=1.4,
    )
    pd.DataFrame(vals).to_csv(TAB / "random-summary.csv", index=False)
    save(f, "10-random-heads")


if __name__ == "__main__":
    detailed()
    randomplot()

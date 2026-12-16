"""Plot all 264 matched source reversals, independently reconstructing the paired labels."""

from compare import *
from art import *
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


def points():
    events = json.loads((HERE / "transfer-prompts.json").read_text())
    toward_first = np.array([i for i, e in enumerate(events) if e["rev"] == 0])
    toward_second = toward_first ^ 3
    assert len(set(toward_first) | set(toward_second)) == 528
    assert all(
        events[j]["rev"] == 1 and events[j]["cities"] == events[i]["cities"]
        for i, j in zip(toward_first, toward_second)
    )
    f, axes = plt.subplots(
        3,
        3,
        figsize=(11.2, 9.05),
        gridspec_kw=dict(
            left=0.152, right=0.984, top=0.794, bottom=0.169, wspace=0.14, hspace=0.49
        ),
    )
    heading(
        f,
        "Does the score follow a change of source?",
        "Before either question   /   Each dot compares two versions of the same event. The cities and the subject stay in place.",
    )
    rows = []
    details = []
    for ri, (kind, model) in enumerate(names.items()):
        s = pd.read_csv(TAB / f"{kind}-transfer-scores.csv")
        stats = pd.read_csv(TAB / f"{kind}-transfer-compare.csv").set_index(
            ["method", "metric"]
        )
        for cj, (method, labeltext) in enumerate(
            [
                ("JPP", "J++ country scores"),
                ("Prefix", "Prefix country scores"),
                ("BestRelative", "Relative city attention"),
            ]
        ):
            ax = axes[ri, cj]
            u = s[method].values
            a, b = u[toward_first], u[toward_second]
            direction = a > b
            correct = (a > 0) & (b < 0)
            assert np.isclose(
                stats.loc[(method, "fixed_subject_shift"), "value"],
                100 * direction.mean(),
            )
            assert np.isclose(
                stats.loc[(method, "source"), "value"], 100 * correct.mean()
            )
            vals = dict(
                model=kind,
                method=method,
                total=len(a),
                right_shift=direction.sum(),
                correct_both=correct.sum(),
                ties=(a == b).sum(),
            )
            for e, mask in [
                ("all", np.ones(len(a), dtype=bool)),
                ("loan", np.array([events[i]["verb"] == "loan" for i in toward_first])),
                (
                    "grant",
                    np.array([events[i]["verb"] == "grant" for i in toward_first]),
                ),
            ]:
                rows.append(
                    dict(
                        **{
                            **vals,
                            "total": int(mask.sum()),
                            "verb": e,
                            "right_shift": int((direction & mask).sum()),
                            "correct_both": int((correct & mask).sum()),
                            "ties": int(((a == b) & mask).sum()),
                        }
                    )
                )
            details.append(
                pd.DataFrame(
                    dict(
                        model=kind,
                        method=method,
                        first_id=toward_first + 224,
                        second_id=toward_second + 224,
                        first_score=a,
                        second_score=b,
                        correct_shift=direction,
                        correct_both=correct,
                    )
                )
            )
            scale = np.max(np.abs(np.r_[a, b])) * 1.07
            ax.set(xlim=(-scale, scale), ylim=(-scale, scale), xticks=[], yticks=[])
            ax.add_patch(Rectangle((0, -scale), scale, scale, fc="#F1EBFD", ec="none"))
            ax.plot(
                [-scale, scale],
                [-scale, scale],
                ls=(0, (3, 2)),
                color=GREY,
                lw=0.95,
                zorder=1,
            )
            ax.axhline(0, color=GREY, lw=0.7, zorder=1)
            ax.axvline(0, color=GREY, lw=0.7, zorder=1)
            for mask, clr in [
                (~direction, GREY),
                (direction & ~correct, TEAL),
                (correct, PURPLE),
            ]:
                ax.scatter(
                    a[mask],
                    b[mask],
                    s=11,
                    alpha=0.60,
                    color=clr,
                    lw=0,
                    clip_on=True,
                    zorder=2,
                )
            ax.set_facecolor("#F6F8FA")
            ax.spines["bottom"].set_visible(False)
            if ri == 0:
                ax.set_title(labeltext, size=11.0, pad=9)
            if cj == 0:
                ax.text(
                    -0.073,
                    0.5,
                    model,
                    ha="right",
                    va="center",
                    transform=ax.transAxes,
                    size=10.3,
                    weight="bold",
                )
            ax.text(
                0.5,
                -0.17,
                f"{100 * direction.mean():.1f}% shifted   /   {100 * correct.mean():.1f}% both correct",
                transform=ax.transAxes,
                fontsize=9.2,
                ha="center",
                va="center",
                weight="bold" if cj == 2 else "normal",
            )
    f.legend(
        handles=[
            Line2D([], [], marker="o", lw=0, ms=6, color=co, label=la)
            for co, la in [
                (PURPLE, "Both choices correct"),
                (TEAL, "Correct shift only"),
                (GREY, "Wrong direction or tie"),
            ]
        ],
        loc="center",
        bbox_to_anchor=(0.52, 0.863),
        ncol=3,
        frameon=False,
        handlelength=1.0,
        fontsize=10.1,
    )
    f.text(
        0.02,
        0.038,
        "Both axes score preference for the first city. Horizontal axis when it supplies the item, vertical axis when it receives it.\nBelow the diagonal, the score changes in the right direction. Only the lower-right quadrant gets both decisions right.\nEach panel shows 264 reversals on its own symmetric scale. All three readouts use the same number of features per model.",
        size=9.8,
        color=TEXT,
        linespacing=1.48,
    )
    pd.DataFrame(rows).to_csv(TAB / "reversal-counts.csv", index=False)
    pd.concat(details).to_csv(TAB / "reversal-points.csv", index=False)
    save(f, "12-verb-reversals")


if __name__ == "__main__":
    points()

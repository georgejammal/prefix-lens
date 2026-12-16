"""Follow-up head-count and depth controls, computed only from city mass and logits."""

from compare import *
from art import *


def study(model, stage, reps=250):
    meta, data, _ = pack(model, stage)
    mass = data[0]["mass"].astype(float)
    rect = diff(mass / np.maximum(mass.sum(-1, keepdims=True), 1e-20))
    depth = np.array([l for l, h in meta["heads"]])
    order = np.argsort(-np.abs(effect(rect[:dev]).mean((0, 1, 2))), kind="stable")
    n = meta["maps"]
    D = n + 1
    pq = diff(data[0]["prefix"])
    jpp = diff(data[0]["jpp"])
    results = []
    draws = []
    selected = order[:n]

    def score(mat, **attrs):
        u = describe(ridge(mat))["single"]
        results.append(dict(model=model, group=stage, **attrs, **summary(u)))

    for dep in sorted(set([5] + [int(np.ceil(D * k / 8)) for k in range(1, 9)])):
        eligible = order[depth[order] < dep]
        for key, z in [
            ("Attention", rect[..., eligible[:n]]),
            ("J++", jpp[..., :dep]),
            ("Prefix", pq[..., np.array([l < dep for l, h in meta["selected"]])]),
        ]:
            if z.shape[-1] > 0:
                score(z, method=key, cut=dep, experiment="depth", features=z.shape[-1])
    for size in sorted(set([1, 2, 4, 8, 16, 31, n, len(order)])):
        score(
            rect[..., order[:size]],
            method="Attention",
            experiment="number",
            cut=D,
            features=size,
        )
    rng = np.random.default_rng(840123)
    for i in range(reps):
        for mode in ["random", "same layer"]:
            if mode == "random":
                p = rng.choice(len(order), size=n, replace=False)
            else:
                p = np.concatenate(
                    [
                        rng.choice(np.where(depth == d)[0], size=cnt, replace=False)
                        for d, cnt in zip(
                            *np.unique(depth[selected], return_counts=True)
                        )
                    ]
                )
            draws.append(
                dict(
                    model=model,
                    group=stage,
                    draw=i,
                    policy=mode,
                    value=describe(ridge(rect[..., p]))["single"].mean(),
                )
            )
    target = np.array([meta["heads"][i] for i in selected])
    pd.DataFrame(
        dict(
            layer=target[:, 0],
            head=target[:, 1],
            dev_shift=effect(rect[:dev]).mean((0, 1, 2))[selected],
        )
    ).to_csv(TAB / f"{model}-{stage}-selected.csv", index=False)
    pd.DataFrame(results).to_csv(TAB / f"{model}-{stage}-depth.csv", index=False)
    pd.DataFrame(draws).to_csv(TAB / f"{model}-{stage}-random.csv", index=False)
    print(
        model,
        stage,
        pd.DataFrame(draws)
        .groupby("policy")
        .value.quantile([0.025, 0.50, 0.975])
        .round(1)
        .to_dict(),
    )


def plot():
    f, axs = plt.subplots(
        1,
        3,
        figsize=(11.9, 5.2),
        gridspec_kw=dict(left=0.07, right=0.975, top=0.693, bottom=0.23, wspace=0.22),
    )
    heading(
        f,
        "How early can we identify the source?",
        "Cumulative depth  /  The classifier can use heads only in blocks up to the indicated depth. Both test sets use the same fitted readout.",
    )
    for i, (kind, ax) in enumerate(zip(names, axs)):
        panel(ax, names[kind])
        ygrid(ax)
        for key, co in [("main", PURPLE), ("transfer", TEAL)]:
            df = pd.read_csv(TAB / f"{kind}-{key}-depth.csv").query(
                "method=='Attention' and experiment=='depth'"
            )
            n = df.cut.max()
            ax.fill_between(df.cut, df.lo, df.hi, color=co, alpha=0.12, lw=0)
            ax.plot(df.cut, df.value, marker="o", c=co, ms=4.3, lw=1.6)
        ax.axhline(50, ls="--", c=GREY, lw=1)
        ax.set_xticks([5, int(n / 2), n])
        ax.set_xlabel("Blocks available", fontsize=9.4)
        ax.set_yticks(
            [40, 50, 60, 70, 80, 90, 100],
            [f"{v}%" for v in range(40, 101, 10)] if not i else [],
        )
        ax.set(xlim=(0, n + 1), ylim=(30, 103))
    f.legend(
        handles=[
            mpl.lines.Line2D([], [], marker="o", lw=2, ms=5, color=c, label=t)
            for c, t in [(PURPLE, "Active and passive voice"), (TEAL, "Opposite verbs")]
        ],
        bbox_to_anchor=(0.51, 0.822),
        loc="center",
        ncol=2,
        frameon=False,
    )
    f.text(
        0.02,
        0.042,
        "At each cutoff, rank available heads on development pairs and keep up to 31, 63 or 59 relative-attention features, respectively.\nThe bands resample 66 country pairs. Qwen contributes only conventional full-attention layers. These curves are exploratory.",
        size=9.35,
        color=TEXT,
        linespacing=1.45,
    )
    save(f, "09-depth")


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "plot":
        plot()
    else:
        for model in sys.argv[2:]:
            study(model, sys.argv[1])

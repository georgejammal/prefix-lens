"""Example selected by event ID before examining attention. Query head chosen on dev."""

from art import *
from compare import *


def summarize(model, group):
    m, r, t = pack(model, group)
    ch = pd.read_csv(TAB / f"{model}-choices.csv").set_index("method")
    ix = int(ch.loc["question", "slot"])
    block, head = m["heads"][ix]
    results = []
    for tag, k in zip(
        ["before", "ask_actor", "ask_recipient", "contrast"], [0, 1, 2, 3]
    ):
        w = (
            r[k]["mass"][224:, ix].astype(float)
            if k < 3
            else (r[1]["mass"][224:, ix].astype(float) - r[2]["mass"][224:, ix]) / 2
        )
        i = np.arange(528)
        act = w[i, i % 2]
        rec = w[i, 1 - i % 2]
        gap = act - rec
        if k == 2:
            gap = -gap
        for mask, s in [
            (i >= 0, "all"),
            ((i // 2) % 2 == 0, "direct"),
            ((i // 2) % 2 == 1, "inverse"),
        ]:

            def pairs(x):
                return x[mask].reshape(66, -1).mean(1) * 100

            results.append(
                dict(
                    model=model,
                    group=group,
                    layer=block,
                    head=head,
                    stage=tag,
                    form=s,
                    actor=act[mask].mean() * 100,
                    recipient=rec[mask].mean() * 100,
                    hits=int((gap[mask] > 0).sum()),
                    n=int(mask.sum()),
                    **summary(pairs(gap > 0)),
                )
            )
    return pd.DataFrame(results)


def example():
    model = "qwen"
    meta, r, e = load(model)
    ch = pd.read_csv(TAB / f"{model}-choices.csv").set_index("method")
    ix = int(ch.loc["question", "slot"])
    block, head = meta["heads"][ix]
    summary_table = summarize("qwen", "main").query("form=='all'").set_index("stage")
    rows = []
    f = plt.figure(figsize=(11.7, 5.75))
    heading(
        f,
        "The same two cities, opposite roles",
        f"Qwen3.6 27B    /    Layer {block}, head {head}    /    Attention to each city as a share of all visible tokens",
    )
    for x, label, color in [
        (0.022, "1    São Paulo    →    Brazil", PURPLE),
        (0.34, "2    Guadalajara    →    Mexico", TEAL),
    ]:
        f.text(x, 0.817, label, size=11.8, weight="bold", color=color)
    f.text(0.705, 0.82, "The prompt omits both country names.", size=9.7, color=TEXT)
    for j, (title, tag) in enumerate(
        zip(
            ["Before a question", "Ask who hosts", "Ask who visits"],
            ["before", "ask_actor", "ask_recipient"],
        )
    ):
        xx = 0.29 + 0.231 * j
        f.text(xx, 0.711, title, size=11, weight="bold")
        f.text(
            xx,
            0.662,
            ["Event period", "Host country", "Guest country"][j],
            size=9.4,
            color=TEXT,
        )
        for i in range(2):
            num = 224 + i
            v = r[j]["mass"][num, ix] * 100
            y = 0.47 - 0.222 * i
            ax = f.add_axes([xx, y, 0.214, 0.129])
            ax.barh([1, 0], [100, 100], height=0.62, color=PALE)
            ax.barh([1, 0], v, color=[PURPLE, TEAL], height=0.62)
            for u, fraction in enumerate(v):
                color = INK if fraction < 70 else "white"
                ax.text(
                    min(96, fraction - 3) if fraction >= 70 else 97,
                    1 - u,
                    f"{fraction:.1f}%",
                    va="center",
                    ha="right",
                    weight="bold",
                    color=color,
                    size=9.6,
                )
            ax.set_xlim(0, 100)
            ax.set_ylim(-0.45, 1.45)
            ax.axis("off")
            rows.append(
                dict(
                    id=num,
                    layer=block,
                    head=head,
                    stage=tag,
                    city1=v[0],
                    city2=v[1],
                    other=100 - sum(v),
                )
            )
    for i in [0, 1]:
        y = 0.47 - 0.222 * i
        f.text(
            0.021,
            y + 0.095,
            ["“The first will host the second.”", "“The second will host the first.”"][
                i
            ],
            size=10.4,
            weight="bold",
        )
        f.text(
            0.021,
            y + 0.027,
            ["Brazil hosts Mexico", "Mexico hosts Brazil"][i],
            size=10.3,
            color=TEXT,
        )
    f.text(
        0.021,
        0.121,
        "Across 528 held-out events, this head assigned more attention to the requested city on",
        size=9.8,
        color=TEXT,
    )
    u = summary_table.loc["ask_actor"]
    v = summary_table.loc["ask_recipient"]
    f.text(
        0.021,
        0.062,
        f"{int(u.hits)}/528 actor questions ({u.value:.1f}%) and {int(v.hits)}/528 recipient questions ({v.value:.1f}%).",
        weight="bold",
        size=10.2,
        color=INK,
    )
    f.text(
        0.021,
        0.006,
        "The remaining attention falls on other tokens. The two questions are run separately. The head was selected on 28 development pairs.",
        size=9.25,
        color=TEXT,
    )
    pd.DataFrame(rows).to_csv(TAB / "qwen-example.csv", index=False)
    save(f, "00-qwen-example")


if __name__ == "__main__":
    import sys

    if "summary" in sys.argv:
        df = pd.concat([summarize(m, g) for m in names for g in ["main", "transfer"]])
        df.to_csv(TAB / "same-head.csv", index=False)
        print(
            df.query("form=='all'")[
                ["model", "group", "layer", "head", "stage", "hits", "value"]
            ]
            .round(1)
            .to_string(index=False)
        )
    else:
        example()

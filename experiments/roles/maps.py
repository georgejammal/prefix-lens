"""Final-row attention maps and direct audit of a specified head."""

from art import *
from compare import *
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize


def maps(kind):
    md = {}
    dat = {}
    marks = {}
    q = pd.read_csv(TAB / f"{kind}-choices.csv").set_index("method")
    for source in ["attention", "question"]:
        frame = pd.read_csv(TAB / f"{kind}-{source}-map.csv")
        for tag in ["active", "passive"]:
            z = frame.pivot(index="layer", columns="head", values="test_" + tag)
            md[source, tag] = z
            dat[source, tag] = z.to_numpy()
        marks[source] = tuple(map(int, q.loc[source, ["layer", "head"]]))
    v = max(abs(m).max() for m in dat.values())
    # Signed square-root keeps faint effects visible and the legend in percentage points.
    end = np.ceil(v)
    f, axs = plt.subplots(
        1,
        4,
        figsize=(12, 5.85),
        gridspec_kw=dict(top=0.726, bottom=0.26, left=0.055, right=0.986, wspace=0.17),
    )
    heading(
        f,
        names[kind] + "    |    Which city does each head follow?",
        "Each cell shows how attention shifts when the actor and recipient exchange roles. Both city orders are included.",
    )
    for i, ((stage, voice), a) in enumerate(dat.items()):
        ax = axs[i]
        z = md[stage, voice]
        layers = z.index.to_numpy()
        head = np.arange(a.shape[1])
        bnd = np.sqrt(end)
        im = ax.imshow(
            np.sign(a) * np.sqrt(abs(a)),
            cmap=cmap,
            vmin=-bnd,
            vmax=bnd,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
        )
        sd = 8 if len(layers) > 35 else 4
        yt = np.arange(0, len(layers), sd)
        ax.set_yticks(yt, layers[yt], fontsize=8.3)
        ax.set_xticks(
            np.arange(0, len(head), 4), np.arange(0, len(head), 4), fontsize=8.3
        )
        for side in ax.spines:
            ax.spines[side].set_visible(False)
        ax.set_title(voice.title() + " voice", size=10.5, pad=7, weight="normal")
        if i == 0:
            ax.set_ylabel("Layer", labelpad=4)
        if i % 2 == 0:
            title = (
                "A    Before either question"
                if i == 0
                else "B    Contrast between questions"
            )
            ax.text(
                0,
                1.18,
                title,
                transform=ax.transAxes,
                fontsize=11.5,
                weight="bold",
                ha="left",
            )
        l, h = marks[stage]
        row = np.where(layers == l)[0][0]
        ax.add_patch(
            Rectangle(
                (h - 0.70, row - 0.70),
                1.4,
                1.4,
                ec=INK,
                lw=1.3,
                fc="none",
                clip_on=False,
            )
        )
        ax.set_xlabel("Head", fontsize=9, labelpad=2)
    bar = f.add_axes([0.34, 0.132, 0.32, 0.022])
    c = f.colorbar(im, cax=bar, orientation="horizontal")
    coords = np.array(
        [-end, -4, -1, 0, 1, 4, end] if end > 6 else [-end, -1, 0, 1, end]
    )
    c.set_ticks(
        np.sign(coords) * np.sqrt(abs(coords)), labels=[str(int(k)) for k in coords]
    )
    c.ax.tick_params(labelsize=8.6, pad=3)
    c.outline.set_visible(False)
    f.text(
        0.326,
        0.142,
        "Toward recipient",
        color=ORANGE,
        ha="right",
        va="center",
        size=9.4,
        weight="bold",
    )
    f.text(
        0.674,
        0.142,
        "Toward actor",
        color=PURPLE,
        ha="left",
        va="center",
        size=9.4,
        weight="bold",
    )
    l, h = marks["attention"]
    u, v = marks["question"]
    f.text(
        0.022,
        0.016,
        f"Development pairs fixed the outlined heads (A, L{l} H{h} and B, L{u} H{v}). Values are percentage points on a signed square-root scale.\nPanel B uses half the difference between the actor and recipient questions. Each panel averages 66 test pairs. Indices start at zero.",
        size=9,
        color=TEXT,
        linespacing=1.45,
    )
    save(f, "02-map-" + kind)


def example():
    m, r, ex = load("olmo")
    q = pd.read_csv(TAB / "olmo-choices.csv").set_index("method")
    a = int(q.loc["question", "slot"])
    layers = m["heads"][a]
    cuts = [
        [0, 11],
        [11, 13],
        [13, 18],
        [18, 22],
        [22, 23],
        [23, 25],
        [25, 27],
        [27, 29],
        [29, 30],
    ]
    # Check token boundaries explicitly against the captured spans for both examples.
    spans = [
        z["spans"]
        for z in json.loads((RAW / "olmo" / "inputs.json").read_text())
        if z["i"] in [224, 225] and z["stage"] == 0
    ]
    assert spans == [[[11, 13], [18, 22]]] * 2
    seen = [
        "Opening",
        "São Paulo",
        "Link",
        "Guadalajara",
        "Period",
        "Subject",
        "Verb",
        "Object",
        "Period",
        "Question",
    ]
    vals = []
    records = []
    for stage in range(3):
        for rid in [224, 225]:
            v = ex[stage, rid][a]
            mass = [100 * v[l:end].sum() for l, end in cuts] + [100 * v[30:].sum()]
            assert abs(sum(mass) - 100) < 0.001
            vals.append(mass)
            records.append(
                dict(
                    stage=stage,
                    event=rid,
                    **{f"{i}_{word}": f for i, (word, f) in enumerate(zip(seen, mass))},
                )
            )
    pd.DataFrame(records).to_csv(TAB / "example-spans.csv", index=False)
    vals = np.array(vals)
    f = plt.figure(figsize=(11.8, 5.25))
    heading(
        f,
        "One head keeps attending to São Paulo when the host changes",
        f"OLMo 3 7B    /    Layer {layers[0]}, head {layers[1]}    /    The first delegation comes from São Paulo. The second comes from Guadalajara.",
    )
    ax = f.add_axes([0.242, 0.246, 0.742, 0.472])
    vals = vals[:, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]
    white = LinearSegmentedColormap.from_list(
        "heat", ["#F7F5FA", "#DAC8F0", "#935ACF", "#56209C"]
    )
    ax.imshow(np.sqrt(vals), vmin=0, vmax=np.sqrt(85), cmap=white, aspect="auto")
    for i in range(6):
        for j in range(10):
            v = vals[i, j]
            text = "–" if i < 2 and j == 9 else f"{v:.1f}" if v >= 0.05 else "<0.1"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if v > 27 else INK,
                size=10,
                weight="bold" if j in [1, 3] else "normal",
            )
    ax.set_xticks(
        range(10),
        [
            "Opening",
            "São Paulo",
            "Link",
            "Guadalajara",
            ".",
            "Subject",
            "will host",
            "Object",
            ".",
            "Question",
        ],
        fontsize=8.6,
    )
    ax.xaxis.tick_top()
    for i in [1, 3]:
        ax.get_xticklabels()[i].set_weight("bold")
    ax.set_yticks(range(6), ["1 → 2", "2 → 1"] * 3, fontsize=9.6)
    for i, label in enumerate(["Event only", "Ask who hosts", "Ask who visits"]):
        ax.text(
            -3.45, i * 2 + 0.5, label, va="center", color=INK, size=10.0, weight="bold"
        )
    for i in [1.5, 3.5]:
        ax.axhline(i, color="white", lw=4)
    for j in np.arange(0.5, 9):
        ax.axvline(j, color="white", lw=0.75)
    ax.spines["bottom"].set_visible(False)
    f.text(
        0.02,
        0.066,
        "Rows show the percentage of attention assigned to each span at the final token. The arrow points from the host to the guest.\nThe host country changes from Brazil to Mexico. Neither name is written. This is the first test pair, shown in its original city order.",
        size=9.6,
        color=TEXT,
        linespacing=1.5,
    )
    save(f, "03-olmo-example")


if __name__ == "__main__":
    import sys

    for kind in sys.argv[1:]:
        maps(kind)
    if "olmo" in sys.argv:
        example()

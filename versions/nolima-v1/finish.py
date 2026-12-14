"""Generate a compact paired report once every method has all 100 trials."""

import csv, json, statistics, zipfile
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

here = Path(__file__).resolve().parent
d = here.parents[1] / "outputs" / here.name


def read(name):
    with (d / name).open() as f:
        return list(csv.DictReader(f))


models = ["qwen", "olmo"]
titles = ["Qwen3.6-27B", "OLMo-3-7B-Instruct"]
B = [1000, 2000, 3000] + list(range(10000, 70001, 10000))
table = {
    (r["model"], r["method"]): r for r in read("results.csv") if r["subset"] == "all"
}
trials = read("prompt-ranks.csv")
assert len(table) == 34 and len(trials) == 3400
assert all(int(v["n"]) == 100 for v in table.values())
arms = (
    [
        ("seven_current", "J++ · 7 layers, current"),
        ("all_current", "J++ · all layers, current"),
        ("seven_prefix", "J++ · 7 layers, all tokens"),
        ("all_prefix", "J++ · all layers, all tokens"),
    ]
    + [(f"prefix_{b}", f"Prefix Lens · {b:,} pairs") for b in B]
    + [("guided_rank", "Guided beam · up to 6 states")]
)
lines = [
    "# NoLiMa · 100 matched prompts",
    "",
    "A hit means that at least one readout ranked the intermediate within the stated cutoff. Each cell gives **target / absent decoy** in percent. The decoy is a diagnostic control. Only the guided beam uses a known label to choose its mixtures.",
    "",
    "![Sampling curves](budgets.png)",
    "",
    "| Method | Qwen R@5 | Qwen R@10 | OLMo R@5 | OLMo R@10 |",
    "|:---|---:|---:|---:|---:|",
]


def fmt(v, k=10):
    return f"{float(v[f'recall{k}_pct']):g} / {float(v[f'decoy{k}_pct']):g}"


for key, label in arms:
    lines.append(
        "| "
        + label
        + " | "
        + " | ".join(fmt(table[m, key], k) for m in models for k in [5, 10])
        + " |"
    )
lines += [
    "",
    "## Does more sampling help?",
    "",
    "Qwen reaches 100% target Recall@10 at 20,000 pairs. Increasing the budget to 70,000 adds nine decoy hits and zero target hits. On OLMo, increasing from 30,000 to 70,000 adds seven targets and sixteen decoys. Seven-layer J++ across all tokens has a larger target–decoy gap than any tested Prefix Lens budget on both models.",
    "",
    "## Where the signal comes from",
    "",
    "We kept the entire prompt intact and restricted which positions counted toward a hit after scoring. The question positions alone recover 83% of targets in both models with about 60 vocabulary projections. This could reflect familiar associations between words in the question and the annotated concept. It does not require retrieval of the correct character.",
    "",
    "| Seven-layer J++ positions | Qwen target / decoy | OLMo target / decoy |",
    "|:---|---:|---:|",
]
for key, label in [
    ("question", "Question"),
    ("needle", "Inserted fact"),
    ("other", "Remaining tokens"),
]:
    cells = []
    for m in models:
        r = next(
            r
            for r in read(m + "-diagnostics.csv")
            if r["method"] == "seven" and r["subset"] == key
        )
        cells.append(f"{r['target10_pct']} / {r['decoy10_pct']}")
    lines.append("| " + label + " | " + " | ".join(cells) + " |")
lines += [
    "",
    "## How often did the same word appear?",
    "",
    "This exploratory check compares the fraction of lists containing the same word across two prompts. A win means a higher fraction when the word is the target than when it is the decoy. We give ties half credit, then average the six words equally. The comparison is descriptive and was added after examining early results.",
    "",
    "| Method | Qwen wins | OLMo wins |",
    "|:---|---:|---:|",
]
wins = {
    (r["model"], r["method"]): float(r["win_pct"])
    for r in read("same-word.csv")
    if r["word"] == "macro_mean"
}
for k, label in arms[2:-1]:
    lines.append(
        "| " + label + " | " + " | ".join(f"{wins[m, k]:.2f}%" for m in models) + " |"
    )
lines += [
    "",
    "## Guided search",
    "",
    "Each search knows the label. A separate search tries to recover the decoy. The counts below include mixtures that reuse cached vocabulary scores. They measure how much searching was needed to reach the stopping condition.",
    "",
    "| Model | Target rank 1 | Decoy rank 1 | Mean candidates for target | Mean candidates for decoy |",
    "|:---|---:|---:|---:|---:|",
]
for m, title in zip(models, titles):
    recs = [json.loads(f.read_text()) for f in sorted((d / m / "beam").glob("*.json"))]
    assert len(recs) == 100
    first = [str(sum(r[k]["rank"] == 1 for r in recs)) for k in ("target", "decoy")]
    means = [
        format(statistics.mean(r[k]["candidates"] for r in recs), ",.0f")
        for k in ("target", "decoy")
    ]
    lines.append("| " + title + " | " + " | ".join(first + means) + " |")
lines += [
    "",
    "## Equal vocabulary budgets",
    "",
    "J++ entries are exact expectations for uniformly sampling distinct layer-position states without replacement. Prefix Lens uses one fixed sample of KV pairs. The entries give target / decoy Recall@10 in percent. A dash means the budget exceeds the number of distinct states.",
    "",
]
fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)
for ax, m, title in zip(axes, models, titles):
    di = read(m + "-diagnostics.csv")
    assert len(read(m + "-audit.csv")) == 100
    lines += [
        "### " + title,
        "",
        "| Projections | J++ 7 layers | J++ all layers | Prefix Lens |",
        "|---:|---:|---:|---:|",
    ]
    for b in B:
        cells = []
        for name in ("seven", "all"):
            options = [
                r
                for r in di
                if r["subset"] == "random_expected"
                and r["method"] == name
                and float(r["mean_readouts"]) == b
            ]
            cells.append(
                f"{options[0]['target10_pct']} / {options[0]['decoy10_pct']}"
                if options
                else "—"
            )
        lines.append(
            f"| {b:,} | " + " | ".join(cells + [fmt(table[m, f"prefix_{b}"])]) + " |"
        )
    lengths = [
        int(r["length"])
        for r in trials
        if r["method"] == "seven_current" and r["model"] == m
    ]
    mean = statistics.mean(lengths)
    n = 63 if m == "qwen" else 31
    question = next(
        x for x in di if x["method"] == "seven" and x["subset"] == "question"
    )
    lines += [
        "",
        f"Prompts span {min(lengths):,}–{max(lengths):,} tokens. Full-prefix J++ averages {7 * mean:,.0f} projections with seven layers and {n * mean:,.0f} with all {n} mapped layers. Seven-layer J++ at question positions alone found the target on {question['target10_pct']} prompts and the decoy on {question['decoy10_pct']}. The model produced the expected character name within 12 greedy tokens on {table[m, 'seven_current']['answers_correct']} prompts.",
        "",
    ]
    for col, color in [("recall10_pct", "#6628BA"), ("decoy10_pct", "#BE570E")]:
        ax.plot(
            [b / 1000 for b in B],
            [float(table[m, f"prefix_{b}"][col]) for b in B],
            color=color,
            marker="o",
            ms=4.2,
            lw=2,
            clip_on=False,
        )
        for name, marker, mult in [("seven_prefix", "D", 7), ("all_prefix", "s", n)]:
            ax.scatter(
                [mean * mult / 1000],
                [float(table[m, name][col])],
                s=49,
                facecolor="white",
                edgecolor=color,
                lw=1.8,
                marker=marker,
                zorder=5,
            )
    ax.set_ylim(-1, 103)
    ax.set_xlim(-1, 74)
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70])
    ax.set_xlabel("Vocabulary projections (thousands)")
    ax.set_title(title, weight="bold", pad=10)
    ax.grid(axis="y", color="#e3e3ea")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Recall@10 (%)")
fig.legend(
    handles=[
        Line2D([], [], color=c, marker="o", label="Prefix Lens · " + s)
        for c, s in [("#6628BA", "target"), ("#BE570E", "decoy")]
    ]
    + [
        Line2D(
            [],
            [],
            color="#555565",
            marker=k,
            mfc="white",
            linestyle="None",
            label="J++ all tokens · " + s,
        )
        for k, s in [("D", "7 layers"), ("s", "all layers")]
    ],
    loc="lower center",
    ncol=4,
    frameon=False,
    fontsize=9,
    columnspacing=1.3,
    handletextpad=0.6,
)
fig.subplots_adjust(bottom=0.24, top=0.88, left=0.075, right=0.98, wspace=0.12)
fig.savefig(d / "budgets.png", dpi=160)
lines += [
    "## Interpretation limits",
    "",
    "The same 100 prompts cover only six different concepts. The expected intermediate and decoy are absent from each prompt. High recall over many lists can coexist with high decoy recovery. Finding the intermediate at a question token may reflect a word association even when the model fails to retrieve the answer. Neither a hit nor a correct name proves that this concept caused the answer. See [the protocol](protocol.md) for the sampling and scoring rules.",
]
(d / "summary.md").write_text("\n".join(lines) + "\n")
with zipfile.ZipFile(d / "NoLiMa-100.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in sorted(d.iterdir()):
        if f.suffix in (".csv", ".md", ".png"):
            z.write(f, f.name)
    for model in models:
        for f in sorted((d / model / "beam").glob("*.json")):
            z.write(f, str(f.relative_to(d)))

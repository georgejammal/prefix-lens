"""Make a human-readable companion and a compact archive of derived data."""

import csv, json, zipfile
from report import HERE, OUT, MODELS
from figure import families


def read(name):
    with (OUT / name).open() as f:
        return list(csv.DictReader(f))


def table(head, values):
    return "\n".join(
        ["| " + " | ".join(head) + " |", "|:--|" + "--:|" * (len(head) - 1)]
        + ["| " + " | ".join(r) + " |" for r in values]
    )


def interval(r):
    return f"[{float(r['delta_low']):+.2f}, {float(r['delta_high']):+.2f}]"


def number(x):
    return f"{float(x):.2f}"


def change(x):
    return f"{float(x):+.2f}"


def summary():
    primary = read("recall10.csv")
    repeats = read("repeats.csv")
    lookup = {(r["model"], r["task"], r["method"]): r for r in primary}
    repeated = {(r["model"], r["task"], r["method"]): r for r in repeats}
    shortlist = json.loads((HERE / "shortlist.json").read_text())
    audit = {m: read(m + "/audit.csv") for m in MODELS}
    nice = {"qwen": "Qwen3.6-27B", "olmo": "OLMo 3 7B Instruct"}
    nick = {
        "native": "Original Prefix Lens",
        "random_k": "Change K layer",
        "random_k_different_tokens": "Change K layer and split tokens",
        "different_tokens": "Split tokens only",
        "random_v": "Change V layer",
        "distant_k_lower": "K below, V above the query",
        "distant_v_lower": "V below, K above the query",
    }
    sec = [
        "# Prefix Lens and the choice of key and value",
        "The original Prefix Lens was the most reliable choice across both models. Moving the key layer and splitting the earlier tokens improved Qwen by 1.28 percentage points over four fresh draws. Its paired 95% interval ran from −0.05 to +2.64 points. OLMo was essentially unchanged.\n\n## First draw across 43 configurations",
    ]
    for m in MODELS:
        ref = lookup[m, "macro", "native"]
        best = max(
            [r for r in primary if r["model"] == m and r["task"] == "macro"],
            key=lambda r: float(r["recall10"]),
        )
        if best["method"] == "native":
            sec.append(
                f"**{nice[m]}** scored {number(ref['recall10'])}% with the original method. None of the 42 alternatives exceeded it. Restricting the query to interior attention layers came closest at {number(lookup[m, 'macro', 'native_interior']['recall10'])}%."
            )
            continue
        sec.append(
            f"**{nice[m]}** scored {number(ref['recall10'])}% with the original method. The highest score was {number(best['recall10'])}% with `{best['method']}` ({change(best['delta_pp'])} points). This recovered {best['gained']} targets missed by the original and lost {best['lost']} targets it had recovered."
        )
    sec.append("![Main readout ablations](kv-comparison.png)")
    sec.append(
        "The chart shows the original method, three restrictions on the attention layer relative to the hidden layer, two different earlier tokens at one layer, two ways of splitting K and V across neighboring attention layers and distinct earlier tokens, the current token only, and the two leading key variants on Qwen. Error bars show 95% prompt bootstrap intervals. The original and both key variants each use 1,000 readouts. The same-layer condition averages 228 for Qwen and 520 for OLMo. Current-token-only uses 945 and 961 respectively. The full sweep appears in [this figure](kv-all.pdf)."
    )
    sec.append("## Four fresh draws")
    sec.append(
        "The six highest-scoring alternatives on the first Qwen draw were fixed before OLMo scoring and repeated against the original method. Each run used a new seed and 1,000 readouts per method on the same prompts. Results below average the four new draws only. A win means higher macro Recall@10 than the original for that seed. These checks measure sampling stability on the benchmark. They do not establish generalization to new prompts."
    )
    for m in MODELS:
        keys = sorted(
            shortlist, key=lambda k: -float(repeated[m, "macro", k]["recall10_mean"])
        )
        sec.append("### " + nice[m])
        sec.append(
            table(
                [
                    "Method",
                    "First (%)",
                    "New mean (%)",
                    "Change (pp)",
                    "Paired 95% interval",
                    "Wins",
                ],
                [
                    [
                        nick[k],
                        number(lookup[m, "macro", k]["recall10"]),
                        number(r["recall10_mean"]),
                        change(r["delta_mean"]) if k != "native" else "—",
                        interval(r) if k != "native" else "—",
                        r["wins"] + "/4" if k != "native" else "—",
                    ]
                    for k in keys
                    for r in [repeated[m, "macro", k]]
                ],
            )
        )
    sec.append("![Paired changes over four new draws](kv-repeats.png)")
    sec.append("## How the key changes affect each task")
    sec.append(
        "**Other K** keeps the current hidden state, query layer, value and earlier position. Sample a different eligible attention layer for the keys. Use its full visible key sequence to compute per-head weights and take the weight at that same earlier position. Keep the gate, output projection and frozen J++ map attached to the query layer."
    )
    sec.append(
        "**Split** makes the same change to the key layer and takes the value from a second, distinct earlier position. Both are synthetic readouts. The model generates as usual. Scores are percentages and changes are in percentage points."
    )
    for m in MODELS:
        sec.append("### " + nice[m])
        for label, data, field, delta in [
            ("First draw", lookup, "recall10", "delta_pp"),
            ("Mean of four new draws", repeated, "recall10_mean", "delta_mean"),
        ]:
            sec.append("**" + label + "**")
            sec.append(
                table(
                    ["Task", "Original", "Other K", "Change", "Split", "Change"],
                    [
                        [
                            task.title(),
                            number(data[m, task, "native"][field]),
                            number(data[m, task, "random_k"][field]),
                            change(data[m, task, "random_k"][delta]),
                            number(data[m, task, "random_k_different_tokens"][field]),
                            change(data[m, task, "random_k_different_tokens"][delta]),
                        ]
                        for task in [
                            "association",
                            "multihop",
                            "multilingual",
                            "poetry",
                            "typo",
                            "macro",
                        ]
                    ],
                )
            )
    sec.append("## Full sweep")
    sec.append(
        "The change in this table is relative to the original 1,000 pairs. The last two columns show mean readouts per prompt. For the comparison at the same number of readouts for every prompt, use `matched_delta` in [macro.csv](macro.csv)."
    )
    for family, items in families:
        sec.append("### " + family)
        sec.append(
            table(
                [
                    "Configuration",
                    "Qwen (%)",
                    "Change",
                    "OLMo (%)",
                    "Change",
                    "N Qwen",
                    "N OLMo",
                ],
                [
                    [
                        label,
                        number(a["recall10"]),
                        change(a["delta_pp"]),
                        number(b["recall10"]),
                        change(b["delta_pp"]),
                        f"{float(a['readouts_mean']):.1f}",
                        f"{float(b['readouts_mean']):.1f}",
                    ]
                    for k, label in items
                    for a, b in [
                        (lookup["qwen", "macro", k], lookup["olmo", "macro", k])
                    ]
                ],
            )
        )
    sec.append("## Checks")
    for m in MODELS:
        a = audit[m]
        sec.append(
            f"**{nice[m]}** had {sum(int(r['pair_drift']) for r in a):,} changes among {sum(int(r['target_decisions']) for r in a):,} original pair–target hit decisions, and {sum(int(r['target_drift']) for r in a)} changes in target recovery after considering all pairs. The minimum cosine similarity between reconstructed and native attention contributions was {min(float(r['min_cosine']) for r in a):.6f}."
        )
    overlap = read("prompt-overlap.csv")
    assert not any(
        int(r["match_count"]) for r in overlap if r["task"] in ("association", "poetry")
    )
    sec.append(
        "None of the poetry or association prompts contained an accepted target token ID at any visible position. The audit covers exact token matches. A related word or rhyme can still cue the answer."
    )
    sec.append(
        "See [protocol.md](protocol.md) for the definitions of each condition and [repeats.csv](repeats.csv) for all four fresh draws. Both results files include individual and simultaneous bootstrap intervals. The calibration of the simultaneous intervals covers the alternatives in that table within a model, excluding the wider history of experiments."
    )
    (OUT / "README.md").write_text("\n\n".join(sec) + "\n")
    (OUT / "protocol.md").write_text((HERE / "protocol.md").read_text())
    with zipfile.ZipFile(
        OUT.parent / "Prefix-Lens-KV-results.zip", "w", zipfile.ZIP_DEFLATED
    ) as z:
        for f in sorted(OUT.rglob("*")):
            if f.is_file() and f.suffix in (".csv", ".md", ".png", ".pdf"):
                z.write(f, f.relative_to(OUT))
        for f in sorted(HERE.glob("*")):
            if f.is_file() and f.suffix in (".py", ".json", ".sbatch", ".sha256"):
                z.write(f, "scripts/" + f.name)


if __name__ == "__main__":
    summary()

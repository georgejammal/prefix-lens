"""Read saved OLMo ranks. No changes to any model, score, or split."""

import json, csv, re
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

home = Path(__file__).resolve().parents[2]
old = home / "outputs/figure1-all-v1/olmo"
new = home / "outputs/context-components-v1"
out = home / "outputs/lens-failures"
cohort = json.loads((old / "cohort.json").read_text())
T = Tokenizer.from_file(str(home / "tmp/context-components/tokenizer/tokenizer.json"))


# Inspect target-level failures and overlaps on OLMo.


def write(name, rows):
    with (out / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


names = ["Logit", "Tuned", "J", "R", "Jpp"]
ranks = {}
for lens in names:
    with np.load(old / f"{lens}.npz") as z:
        assert z["signature"].item() == cohort["signature"]
        ranks[lens] = z["ranks"]
        assert ranks[lens].shape == (286, 31)
extras = list(csv.DictReader((new / "olmo-ranks.csv").open()))
assert len(extras) == 286
components = {
    "heads31": "map/only/specificQ",
    "memory31": "map/only/memory",
    "folded_heads31": "map/fold/specificQ",
}
standalone = {n: [] for n in components}
for i in range(227):
    with np.load(new / "olmo" / "confirm" / f"{i:03d}.npz") as z:
        assert z["item"].item() == cohort["cases"][i]["item"]
        assert list(z["targets"]) == list(cohort["targets"][i])
        for n, k in components.items():
            standalone[n].extend(z["ranks"][list(z["names"]).index(k)].min(0).tolist())
tasks = ["multihop", "multilingual", "typo", "association", "poetry"]
ref = {}
slots = {}
for task in tasks:
    path = (
        Path(__file__).resolve().parents[2]
        / f"third_party/jpp_lens/data/jlens/evaluations/lens-eval-{task}.json"
    )
    for item in json.loads(path.read_text())["items"]:
        ref[task, item["name"]] = item["prompt"]
        if task == "multilingual":
            for form, role in zip(
                item["intermediates"],
                ["language", "relation", "source_concept", "answer_concept"],
                strict=True,
            ):
                slots[item["name"], form] = role
rows = []
for c, ids, labels in zip(
    cohort["cases"], cohort["ids"], cohort["targets"], strict=True
):
    text = T.decode(ids, skip_special_tokens=True)
    task = c["task"]
    prompt = ref[task, c["item"]]
    expected = prompt[: prompt.rfind("\n") + 1] if task == "poetry" else prompt
    assert text == expected, (text, expected)
    for label, forms in labels.items():
        i = len(rows)
        x = extras[i]
        assert (task, c["item"], label) == (x["task"], x["item"], x["label"])
        scores = {k: int(m[i].min()) for k, m in ranks.items()}
        assert scores["Jpp"] == int(x["archive_jpp"]) and scores["Logit"] == int(
            x["archive_logit"]
        )
        best = min(scores.values())
        rows.append(
            dict(
                task=task,
                item=c["item"],
                target=label,
                role=slots.get((c["item"], label), "")
                if task == "multilingual"
                else "",
                visible_prefix=text.replace("\n", "\\n"),
                target_id_visible=bool(set(ids).intersection(forms)),
                target_word_visible=bool(
                    re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", text, re.I)
                ),
                **scores,
                best_baseline_rank=best,
                missed_by_all=best > 10,
                **{k: v[i] for k, v in standalone.items()},
                component_run_jpp=int(x["control"]),
                memory62=int(x["only/memory"]),
                head_group62=int(x["only/specificQ"]),
                primary62=int(x["primary"]),
                sampled62=int(x["archive_pairs_62"]),
                sampled1000=int(x["archive_pairs_1000"]),
            )
        )
assert len(rows) == 286
write("olmo-targets.csv", rows)
both = [r for r in rows if r["missed_by_all"]]
write("olmo-shared-misses.csv", both)
summary = []
for t in tasks + ["all"]:
    subset = [r for r in rows if t in ("all", r["task"])]
    m = [r for r in subset if r["missed_by_all"]]
    print(
        t,
        "visible",
        [
            r["target"]
            for r in subset
            if r["target_id_visible"] or r["target_word_visible"]
        ],
    )
    row = dict(
        task=t,
        prompts=len(set(r["item"] for r in subset)),
        targets=len(subset),
        seven_layer_shared_misses=sum(
            all(ranks[k][i, cohort["anchors"]].min() > 10 for k in names)
            for i, r in enumerate(rows)
            if t in ("all", r["task"])
        ),
        all_layer_shared_misses=len(m),
        missed_and_visible=sum(
            r["target_word_visible"] or r["target_id_visible"] for r in m
        ),
        **{
            k: sum(r[k] <= 10 for r in m)
            for k in [
                "heads31",
                "memory31",
                "folded_heads31",
                "primary62",
                "memory62",
                "head_group62",
                "sampled62",
                "sampled1000",
            ]
        },
    )
    print(list(row.values()))
    summary.append(row)
write("olmo-counts.csv", summary)
for role in ["language", "relation", "source_concept", "answer_concept"]:
    group = [r for r in rows if r["role"] == role]
    print(
        role,
        len(group),
        sum(r["missed_by_all"] for r in group),
        [
            (m, sum(r[m] <= 10 for r in group))
            for m in [*names, *components, "sampled1000"]
        ],
    )
write("olmo-still-missed.csv", [r for r in both if r["sampled1000"] > 10])
# Combined runs use the control recalculated in their own pass.
# Ranks can differ from the archive, so check top-ten agreement separately.
for r in rows:
    base = r["component_run_jpp"]
    assert (base <= 10) == (r["Jpp"] <= 10)
    assert min(base, r["memory31"]) == r["memory62"]
    assert min(base, r["heads31"]) == r["head_group62"]

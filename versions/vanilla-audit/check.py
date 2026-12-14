"""Recompute the released split and compare saved Qwen baseline predictions. No model inference."""

import json, logging, os
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from jlens.hf import HFLensModel
from lens_evals.readout_evals.readout_eval_items import (
    MACRO_EVALS,
    load_recipe_items,
    split_fitting_items,
    non_semantic_token_ids,
)
from lens_evals.readout_evals.readout_evals import _item_readout_and_candidates
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_over_layers
from lens_evals.eval_utils import all_non_semantic_token_ids
from workspace_lens.config import QWEN3_6_27B_RECIPE_READOUT_LAYERS as layers

logging.disable(logging.WARNING)
base = Path(__file__).resolve().parents[2]
out = base / "outputs/vanilla-audit"
r7 = base / "outputs/results/R7/Qwen3.6-27B"
os.chdir(base / "work/jpp_lens")
# Check the public J++ evaluator against saved predictions, denominators, readout
# positions and tie policy.


class TokenizerOnly:
    tokenizer = AutoTokenizer.from_pretrained(
        str(base / "work/q27tok"), local_files_only=True
    )
    input_device = torch.device("cpu")
    encode = HFLensModel.encode


model = TokenizerOnly()
assert model.tokenizer.bos_token_id is None
key = lambda x: (x.eval_slug, x.name)
recipe = load_recipe_items()
prep = {key(x): _item_readout_and_candidates(model, x, 512) for x in recipe}
eligible = [x for x in recipe if prep[key(x)] is not None]
fit, test = split_fitting_items(eligible, seed=0)
print("correctness,scoreable,fit,test", len(recipe), len(eligible), len(fit), len(test))
manifest = pd.read_csv(
    base / "outputs/results/R0/published-model-split.csv", keep_default_na=False
)
for split, part in [("fit", fit), ("held-out", test)]:
    assert {key(x) for x in part} == set(
        manifest.loc[manifest.split == split, ["eval", "item"]].itertuples(
            index=False, name=None
        )
    )
assert not set(map(key, fit)).intersection(map(key, test))
mask = set(non_semantic_token_ids(model.tokenizer, vocab_size=248320))
live_mask = all_non_semantic_token_ids(model.tokenizer, 248320)
print(
    "mask sizes and symmetric difference",
    len(mask),
    len(live_mask),
    len(mask ^ live_mask),
)
print(
    "extra exclusions",
    [(i, model.tokenizer.decode([i])) for i in sorted(live_mask - mask)],
)
assert all(
    live_mask.isdisjoint(forms)
    for x in eligible
    for forms in prep[key(x)].candidate_ids_by_intermediate.values()
)
assert mask == set(
    json.loads((base / "work/qwen-sweep-v3/vocabulary-mask.json").read_text())["qwen"]
)
cases = json.loads((base / "work/qwen-sweep-v3/qwen.json").read_text())
data = base / "outputs/live-kv-v1/qwen/readout"
assert len(list(data.glob("*.npz"))) == len(test) == len(cases)
results = []
positions = []
for i, x in enumerate(test):
    task, item = key(x)
    s = prep[key(x)]
    raw = s.input_ids_Int_1S[0].tolist()
    prefix = raw[: s.readout_position + 1]
    forms = s.candidate_ids_by_intermediate
    c = cases[i]
    with np.load(data / f"{i:03}.npz") as z:
        assert key(x) == (str(z["task"]), str(z["item"])) == (c["task"], c["item"])
        assert c["ids"] == z["ids"][0].tolist() == prefix
        assert z["labels"].tolist() == list(forms)
        assert {k: sorted(v) for k, v in c["labels"].items()} == {
            k: sorted(v) for k, v in forms.items()
        }
        positions.append(
            dict(
                task=task,
                item=item,
                prompt_tokens=len(raw),
                visible_tokens=len(prefix),
                suffix_tokens=len(raw) - len(prefix),
                readout_id=prefix[-1],
                targets=len(forms),
            )
        )
        for arm in ("jpp", "logit"):
            ranks = z[arm + "_ranks"][:7]
            lists = z[arm + "_top10"][:7]
            assert not np.isin(lists, list(mask)).any()
            for j, (label, accepted) in enumerate(forms.items()):
                literal = np.isin(lists, accepted).any(1)
                assert (literal <= (ranks[:, j] <= 10)).all()
                for ix, l in enumerate(layers):
                    results.append(
                        [
                            task,
                            item,
                            label,
                            l,
                            arm,
                            int(ranks[ix, j]),
                            len(accepted),
                            bool(literal[ix]),
                        ]
                    )
pd.DataFrame(positions).to_csv(out / "readout-positions.csv", index=False)
print(
    pd.DataFrame(positions)
    .groupby("task")
    .agg({"suffix_tokens": ["min", "max"], "targets": "sum"})
)
cols = ["eval", "item", "intermediate", "layer"]
live = pd.DataFrame(results, columns=cols + ["lens", "rank", "n_candidates", "literal"])


def load(path, name):
    d = pd.read_csv(r7 / path, keep_default_na=False)
    return d[d.lens == name].copy()


cpu = load("stock-cpu/held-out-ranks.csv.gz", "Jpp")
off = load("stock-offload/held-out-ranks.csv.gz", "Jpp")
shard = load("held-out-ranks.csv.gz", "Jpp")
joint = load("hybrid-fit-ranks.csv.gz", "identity_0.0").assign(lens="Jpp")
assert set(zip(joint["eval"], joint.item)) == set(map(key, fit))
all409 = pd.concat([cpu, joint], ignore_index=True)
assert not all409.duplicated(cols).any()


def score(d, source):
    q = pass_at_k_over_layers(d, [1, 10])
    return q.assign(source=source, percent=100 * q.pass_at_k).drop(columns="pass_at_k")


scores = [
    score(d, k)
    for k, d in [
        ("cpu", cpu),
        ("offload", off),
        ("3-GPU", shard),
        ("live", live),
        ("all409-diagnostic", all409),
        ("fit80-diagnostic", joint),
    ]
]
table = pd.concat(scores)
lit = score(live.assign(rank=np.where(live.literal, 10, 11)), "literal-10")
table = pd.concat([table, lit[lit.k == 10]])
table.to_csv(out / "metrics.csv", index=False)
print(
    table[table.k == 10]
    .pivot(index=["source", "lens"], columns="eval", values="percent")
    .round(4)
    .to_string()
)
for arm in ("jpp", "logit"):
    d = live[live.lens == arm]
    idx = cols + ["n_candidates"]
    ref = d.set_index(idx)["rank"].sort_index()
    frame = ref.to_frame("live")
    for name, df in (
        [("stock_cpu", cpu), ("stock_offload", off), ("three_gpu", shard)]
        if arm == "jpp"
        else [("three_gpu", load("held-out-ranks.csv.gz", "logit"))]
    ):
        other = df.set_index(idx)["rank"].sort_index()
        assert ref.index.equals(other.index) and ref.index.is_unique
        frame[name] = other
    frame["literal_hit"] = d.set_index(idx).literal
    frame.to_csv(out / f"{arm}-layer-ranks.csv")
    hits = frame.drop(columns="literal_hit") <= 10
    hits["literal_hit"] = frame.literal_hit
    passed = hits.groupby(level=[0, 1, 2]).any()
    passed.to_csv(out / f"{arm}-target-hits.csv")
    for name in hits.columns[1:]:
        print(
            arm,
            name,
            "layer flips",
            sum(hits.live != hits[name]),
            "target gains/losses",
            sum(passed.live & ~passed[name]),
            sum(~passed.live & passed[name]),
        )
        print(passed[passed.live != passed[name]].index.tolist()[:10])
# Same frozen maps and scores for every resplit. This cannot simulate refitting.
item_scores = all409.groupby(cols[:3])["rank"].min().le(10).groupby(level=[0, 1]).mean()
values = [
    np.array([item_scores[key(x)] for x in eligible if x.eval_slug == t])
    for t in sorted(MACRO_EVALS)
]


def resplit(seed):
    rng = np.random.default_rng(seed)
    return 20 * sum(
        a[rng.permutation(len(a))[int(0.2 * len(a)) :]].mean() for a in values
    )


macros = np.array([resplit(i) for i in range(10000)])
assert np.isclose(
    macros[0], table.query('source=="cpu" and k==10 and eval=="macro"').percent.iloc[0]
)
print(
    "frozen-map split sensitivity",
    np.quantile(macros, [0, 0.025, 0.5, 0.975, 1]),
    "rounds to 55.2",
    np.sum(np.round(macros, 1) == 55.2),
)
pd.DataFrame(dict(seed=np.arange(len(macros)), diagnostic_macro=macros)).to_csv(
    out / "seed-sensitivity.csv", index=False
)
# Table 3a then 3b. Rows in each are Logit, J, R, J++. Each column is a task.
published = np.array(
    [
        [18.4, 12.8, 28.1, 1, 0],
        [34.7, 22, 29.2, 4.9, 0],
        [29.6, 22, 34.4, 5.9, 0],
        [34.7, 42.4, 67.7, 14.7, 2.5],
        [55.1, 30.7, 57.3, 8.8, 3.7],
        [56.1, 47.4, 60.4, 10.8, 3.7],
        [59.2, 47.4, 66.7, 12.7, 2.5],
        [67.3, 74.6, 91.7, 37.3, 4.9],
    ]
)


def compatible(grid, p):
    return bool(
        np.min(np.abs(grid - p)) <= 0.0500000001
    )  # allow either rounding at an exact half


checks = []
full_percent = []
for j, task in enumerate(MACRO_EVALS):
    for name, subset in [("held-out", test), ("all", eligible)]:
        counts = Counter(
            len(prep[key(x)].candidate_ids_by_intermediate)
            for x in subset
            if x.eval_slug == task
        )
        n = sum(counts.values())
        # Exact attainable fractions including partial credit, independent of model quality.
        scale = int(np.lcm.reduce(list(counts)))
        sums = {0}
        for k, m in counts.items():
            sums = {u + r * (scale // k) for u in sums for r in range(k * m + 1)}
        grid = 100 * np.array(sorted(sums)) / (n * scale)
        fits = [compatible(grid, p) for p in published[:, j]]
        if name == "all":
            matches = [grid[np.abs(grid - p) <= 0.0500000001] for p in published[:, j]]
            assert all(len(v) == 1 for v in matches)
            full_percent.append([v[0] for v in matches])
        options = []
        if set(counts) == {1}:
            options = [
                size
                for size in range(1, sum(x.eval_slug == task for x in eligible) + 1)
                if all(
                    compatible(np.arange(size + 1) * 100 / size, p)
                    for p in published[:, j]
                )
            ]
        checks.append(
            dict(
                task=task,
                split=name,
                n=n,
                targets_per_prompt=str(dict(counts)),
                possible_8_cells=sum(fits),
                published_Jpp_10=published[-1, j],
                possible_Jpp_10=fits[-1],
                nearest_Jpp_10=grid[np.argmin(abs(grid - published[-1, j]))],
                common_n_if_single_target=options,
            )
        )
print(pd.DataFrame(checks).to_string(index=False))
pd.DataFrame(checks).to_csv(out / "denominator-check.csv", index=False)
# Check the earlier Prefix Lens implementation separately from the live pipeline.
repo = base / "prefix-lens"
assert json.loads((repo / "benchmark/qwen.json").read_text()) == cases
assert (
    set(json.loads((repo / "benchmark/vocabulary-mask.json").read_text())["qwen"])
    == mask
)
prior = (
    pd.read_csv(repo / "results/target-ranks.csv", keep_default_na=False)
    .query('model=="qwen"')
    .rename(columns={"task": "eval", "target": "intermediate"})
    .set_index(cols[:3])
)
summary = pd.read_csv(out / "jpp-target-hits.csv", keep_default_na=False).set_index(
    cols[:3]
)
assert summary.index.equals(prior.sort_index().index)
summary["earlier_prefix"] = prior.baseline.le(10)
print(
    "earlier baseline changes",
    summary[summary.earlier_prefix != summary.live].index.tolist(),
)
print(
    "earlier macro",
    summary.earlier_prefix.groupby(level=[0, 1]).mean().groupby(level=0).mean().mean()
    * 100,
)
summary.to_csv(out / "jpp-target-hits.csv")
extra = sorted(live_mask - mask)
pd.DataFrame(
    [(i, model.tokenizer.decode([i])) for i in extra], columns=["token_id", "token"]
).to_csv(out / "extra-live-exclusions.csv", index=False)
# Figure 1 top words, read from the published image, with leading spaces represented literally.
example = next(c for c in cases if c["item"] == "func-pumps-chambers")
with np.load(data / f"{example['index']:03}.npz") as d:
    tokens = [model.tokenizer.decode([int(t)]) for t in d["jpp_top10"][:7, 0]]
    figure = pd.DataFrame(
        dict(
            layer=layers,
            figure1=[
                " and",
                " Texas",
                " heart",
                " heart",
                " cardiac",
                " cardiac",
                " cardiac",
            ],
            live=tokens,
            live_heart_rank=d["jpp_ranks"][:7, 0],
        )
    )
    for tag, r in [("cpu", cpu), ("offload", off), ("three_gpu", shard)]:
        figure[tag + "_heart_rank"] = (
            r[r.item == example["item"]].sort_values("layer")["rank"].to_list()
        )
    print(figure.to_string(index=False))
    figure.to_csv(out / "figure1-example.csv", index=False)
print(
    "total compatible scores",
    pd.DataFrame(checks).groupby("split").possible_8_cells.sum().to_dict(),
)
print("live counts", summary.sum().to_dict())
# Confirm the macro table used for the live writeup directly against the released scorer.
published_local = pd.read_csv(base / "outputs/live-kv-v1/qwen-recall.csv")
for arm in ["jpp", "logit"]:
    for r in table.query('source=="live" and k==10 and lens==@arm').itertuples():
        hit = published_local.query("lists==7 and arm==@arm and task==@r.eval")
        assert len(hit) == 1 and np.isclose(hit.recall10.iloc[0], r.percent)
print("Verified live summary against upstream scoring.")

# This is a consistency test only. Feasible totals do not recover which items were scored.
grid = pd.DataFrame(np.array(full_percent).T, columns=MACRO_EVALS)
grid["implied_macro"] = grid.mean(axis=1)
grid["reported_macro"] = [12, 18.2, 18.4, 32.4, 31.1, 35.7, 37.7, 55.2]
assert ((grid.implied_macro - grid.reported_macro).abs() <= 0.0500000001).all()
grid["lens"] = ["Logit", "J", "R", "Jpp"] * 2
grid["k"] = [1] * 4 + [10] * 4
grid.to_csv(out / "full-pool-feasibility.csv", index=False)
print("All eight implied macros match after rounding.")

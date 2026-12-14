"""Average the exact expected hit probability over five fixed 1,000-pair samples."""

import numpy as np, json, csv
from collections import defaultdict
from pathlib import Path

out = Path("outputs/depth-review")
rows = []
for model, n in [("qwen", 63), ("olmo", 31)]:
    folder = Path("outputs/figure1-all-v1") / model
    meta = json.load(open(folder / "cohort.json"))
    jpp = np.load(folder / "Jpp.npz")
    r = jpp["ranks"]
    offset = 0
    groups = defaultdict(list)
    for ix, c in enumerate(meta["cases"]):
        labels = meta["targets"][ix]
        ref = r[offset : offset + len(labels)]
        offset += len(labels)
        with (
            np.load(f"outputs/kv-block-v1/{model}/prompts/{ix:03d}.npz") as orig,
            np.load(f"outputs/kv-geometry-v1/{model}/repeat/{ix:03d}.npz") as rep,
        ):
            assert list(labels) == list(rep["targets"]) == list(orig["targets"])
            assert (
                str(rep["methods"][0]) == "native"
                and (rep["sizes"][:, 0] == 1000).all()
            )
            assert np.array_equal(orig["ids"].ravel(), rep["ids"].ravel())
            counts = np.vstack(
                [(orig["ranks"][0] <= 10).sum(0), rep["hits"][:, 0].astype(int)]
            )

            def expectation(k):
                draws_left = 1000 - np.arange(k)
                return 1 - np.prod(
                    np.maximum(0, 1 - counts[:, :, None] / draws_left), axis=-1
                )

            v = np.stack([expectation(7), expectation(n), counts > 0], axis=0).mean(-1)
            base = np.array(
                [
                    (ref[:, jpp["anchors"]] <= 10).any(1).mean(),
                    (ref <= 10).any(1).mean(),
                ]
            )
            groups[c["task"]].append(np.r_[v.ravel(), base] * 100)
    macro = np.mean([np.mean(g, axis=0) for g in groups.values()], axis=0)
    for index, b in enumerate([7, n, 1000]):
        exp = macro[index * 5 : index * 5 + 5]
        rows.append(
            dict(
                model=model,
                projections=b,
                expected_prefix_macro=round(exp.mean(), 4),
                baseline_jpp_macro=round(macro[15 + index], 4) if index < 2 else "",
                **{f"bank_{i + 1}": round(x, 4) for i, x in enumerate(exp)},
            )
        )
with (out / "expected-recall.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

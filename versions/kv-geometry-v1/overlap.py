"""Check exact accepted token IDs throughout each visible prompt."""

import json
from collections import Counter
import numpy as np
from report import HERE, OUT, MODELS, save


def main():
    items = []
    for model in MODELS:
        bench = json.loads(
            (
                HERE.parent / "blind-prefix-v1" / "benchmark" / f"{model}.json"
            ).read_text()
        )
        counts = Counter()
        for i, case in enumerate(bench):
            with np.load(OUT / model / "prompts" / f"{i:03d}.npz") as z:
                assert (case["item"], case["ids"], list(case["labels"])) == (
                    str(z["item"]),
                    list(z["ids"]),
                    list(z["targets"]),
                )
                R = z["ranks"]
                I = z["indices"]
                names = list(z["names"])
                methods = ["native", "random_k"]
                for b, (label, ok) in enumerate(case["labels"].items()):
                    idx = [j for j, token in enumerate(case["ids"]) if token in ok]
                    row = dict(
                        model=model,
                        task=case["task"],
                        index=i,
                        item=case["item"],
                        target=label,
                        match_count=len(idx),
                        matching_lags=",".join(
                            str(len(case["ids"]) - 1 - j) for j in idx
                        ),
                    )
                    for m in methods:
                        ix = I[names.index(m)]
                        assert ix.min() >= 0
                        row[m] = int((R[ix, b] <= 10).any())
                    items.append(row)
                    counts[case["task"]] += bool(idx)
        print(model, counts)
    save(OUT / "prompt-overlap.csv", items)


if __name__ == "__main__":
    main()

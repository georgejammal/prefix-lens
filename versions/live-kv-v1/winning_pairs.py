"""Reconstruct every tied Qwen candidate using the exact proposal order."""

from collections import Counter
import json
import numpy as np
from report import OUT, write

totals, records = [], []
for path in sorted((OUT / "qwen/swap").glob("*.json")):
    d = json.loads(path.read_text())
    main = [
        r
        for r in d["rows"]
        if r["variant"] == "main" and r["before"] == 1 and r["first"] == 1
    ]
    if not main:
        continue
    rng = np.random.default_rng(2026121207 + d["index"])
    shape = (63, 15, main[0]["positions"])
    pool = np.prod(shape)
    order = rng.choice(pool, min(10000, pool), replace=False)[:993]
    left, right, lag = np.unravel_index(order, shape)
    right = right * 4 + 3
    for a in ("jpp", "logit"):
        selected = d["selected"][a]
        ranks = np.array(selected["clean_ranks"][7:])
        tied = np.flatnonzero(ranks == ranks.min())
        first = tied[0]
        assert [left[first], right[first]] == selected["layers"]
        assert lag[first] + 1 == selected["lag"] and first + 8 == selected["list"]
        votes = Counter()
        pairs = set()
        for j in tied:
            pair = tuple(sorted({int(left[j]), int(right[j])}))
            votes.update(pair)
            pairs.add(pair)
            records.append(
                dict(
                    prompt=d["name"],
                    lens=a,
                    rank=ranks[j],
                    list=j + 8,
                    current_layer=left[j],
                    attention_layer=right[j],
                    lag=lag[j] + 1,
                    used=j == first,
                )
            )
        totals.append(
            dict(
                prompt=d["name"],
                lens=a,
                rank=ranks[first],
                winning_lists=len(tied),
                distinct_layer_sets=len(pairs),
                distinct_layers=len(votes),
                layer_counts=json.dumps(dict(votes.most_common())),
            )
        )
assert len(totals) == 134
write("qwen-winning-pairs", records)
write("qwen-ties", totals)

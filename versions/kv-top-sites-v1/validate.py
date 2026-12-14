"""Independent cap, replay and eligibility checks using only saved trial ranks."""

from pathlib import Path
import csv, json
from collections import defaultdict, Counter

out = Path(__file__).resolve().parents[2] / "outputs"


def index(folder):
    with (out / folder / "trials.csv").open() as f:
        return {
            (r["index"], r["method"], float(r["strength"])): r
            for r in csv.DictReader(f)
        }


old = index("kv-producer-v1")
old.update({k: v for k, v in index("kv-suffix-v1").items() if k[-1] == 3})
new = index("kv-top-sites-v1")
checks = Counter()
mismatches = Counter()
items = {x[0] for x in new}
assert len(new) == len(items) * 136
for (i, method, s), r in new.items():
    vanilla = old[i, "vanilla", s]
    assert r["clean_original"] == "1" and r["top5_eligible"] == vanilla["top5_eligible"]
    if method == "vanilla":
        prev = vanilla
        tag = "vanilla"
    else:
        family, b = method.rsplit("_", 1)
        actual = min(int(b), int(r["n_edges"]))
        assert int(r["sites"]) == actual
        if family.startswith("random_") or int(r["n_edges"]) > int(b):
            continue
        prev = old[i, family + "_local", s]
        tag = "all qualifying"
    for h in ["hit1", "hit5"]:
        if h == "hit5" and r["top5_eligible"] != "True":
            continue
        checks[tag, h] += 1
        if r[h] != prev[h]:
            mismatches[tag, h] += 1
print(len(items), "prompt masks and eligibility checked")
for k in checks:
    print(k, "replay discrepancies:", mismatches[k], "of", checks[k])

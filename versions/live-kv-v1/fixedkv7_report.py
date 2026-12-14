"""Pair the fixed seven-depth Qwen swaps to the same prompts and strengths."""

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "outputs/live-kv-v1"
OUT = ROOT / "qwen-fixedkv7"
LAYERS = [7, 15, 23, 35, 39, 51, 55]
SCALES = (0.5, 1.0, 2.0, 4.0)


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def references():
    with (ROOT / "qwen-layer-types/per-prompt.csv").open() as f:
        ref = {
            (r["item"], float(r["scale"]), r["method"]): r for r in csv.DictReader(f)
        }
    with (ROOT / "qwen-groupmax7/prompt-ranks.csv").open() as f:
        grp = {(r["item"], float(r["strength"])): r for r in csv.DictReader(f)}
    assert len(grp) == 268
    groups = {i: json.loads(r["layers"]) for (i, s), r in grp.items() if s == 2}
    assert len(groups) == 67
    for held in [None, *groups]:
        # Check whether each individual prompt could change the selected modal layers.
        bands = zip(*(g for i, g in groups.items() if i != held))
        assert [Counter(layers).most_common(1)[0][0] for layers in bands] == LAYERS
    return ref, grp


def main():
    ref, grp = references()
    results = {}
    for path in sorted((ROOT / "qwen/fixedkv7-swap-v1").glob("*.json")):
        d = json.loads(path.read_text())
        item = d["item"]
        assert len(d["rows"]) == 4
        for row in d["rows"]:
            s = row["scale"]
            old = grp[item, s]
            linear = ref[item, s, "fixed_linear"]
            full = ref[item, s, "fixed_full"]
            assert old["source"] == d["source"] == linear["source"] == full["source"]
            assert old["vanilla"] == linear["rank"]
            assert sorted(row["layers"]) == LAYERS
            for r in (linear, full):
                assert int(r["prior"]) == row["prior"] == int(old["prior_rank"])
                assert int(r["positions"]) == row["positions"] == int(old["positions"])
            assert (item, s) not in results
            results[item, s] = dict(
                item=item,
                source=d["source"],
                strength=s,
                positions=row["positions"],
                clean_alternative_rank=row["prior"],
                vanilla=int(linear["rank"]),
                even_full=int(full["rank"]),
                per_prompt_grouped=int(old["grouped_layers"]),
                fixed_kv=row["rank"],
                fixed_layers=LAYERS,
                next_token=row["next_token"],
            )
    assert set(results) == set(grp)
    summary = []
    paired = []
    for s in SCALES:
        rows = {i: r for (i, t), r in results.items() if t == s}
        for m in ("vanilla", "even_full", "per_prompt_grouped", "fixed_kv"):
            counts = dict(strength=s, method=m)
            for k in (1, 5):
                allowed = {
                    i
                    for i, r in rows.items()
                    if k == 1 or r["clean_alternative_rank"] > 5
                }
                assert len(allowed) == (67 if k == 1 else 58)
                hits = {i for i in allowed if rows[i][m] <= k}
                ours = {i for i in allowed if rows[i]["fixed_kv"] <= k}
                counts.update(
                    {
                        f"hits{k}": len(hits),
                        f"n{k}": len(allowed),
                        f"percent{k}": round(100 * len(hits) / len(allowed), 2),
                    }
                )
                if m != "fixed_kv":
                    paired.append(
                        dict(
                            strength=s,
                            cutoff=k,
                            reference=m,
                            both=len(ours & hits),
                            gained=len(ours - hits),
                            lost=len(hits - ours),
                            neither=len(allowed - (ours | hits)),
                            gained_prompts="|".join(sorted(ours - hits)),
                            lost_prompts="|".join(sorted(hits - ours)),
                        )
                    )
            summary.append(counts)
    OUT.mkdir(exist_ok=True)
    write("results", summary)
    write("prompt-ranks", list(results.values()))
    write("paired", paired)


if __name__ == "__main__":
    main()

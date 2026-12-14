"""Within-prompt location rates, ceilings and single-state clustering from exact hits."""

from collections import defaultdict
from pathlib import Path
import csv, json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "outputs/qwen-prefix-oracle-v1/prompts"
OUT = ROOT / "outputs/qwen-oracle-geometry-v1"
CASES = json.loads((ROOT / "work/qwen-sweep-v3/qwen.json").read_text())


def write(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def unpack(bank):
    u, v = bank.T.astype("int32")
    p, q = u // 63, np.maximum(v, 0) // 63
    l, m = u % 63, np.maximum(v, 0) % 63
    single = v < 0
    q = np.where(single, p, q)
    m = np.where(single, l, m)
    dt = abs(p - q)
    dl = abs(l - m)
    family = np.select([single, dt == 0, dl == 0], [0, 1, 2], default=3)
    return single, p, q, l, m, dt, dl, family


def gap(x):
    """Mean distance over all unordered distinct pairs."""
    x = np.sort(x)
    n = len(x)
    return 2 * float(np.dot(2 * np.arange(n) - n + 1, x)) / (n * (n - 1))


def main():
    summary = defaultdict(list)
    cluster = []
    idxbound = []
    novel_by_task = defaultdict(int)
    for i, c in enumerate(CASES):
        with np.load(INPUT / f"{i:03d}.npz") as f:
            bank, h = f["bank"], f["hits"]
        single, p, q, l, m, dt, dl, family = unpack(bank)
        site_ids = bank[single, 0]
        assert len(site_ids) == 63 * len(c["ids"])
        singles = np.empty((len(site_ids), h.shape[1]), dtype=bool)
        singles[site_ids] = h[single]
        ep = singles[bank[:, 0]] | singles[bank[:, 1].clip(min=0)]
        pure = h[single].any(0)
        mixture_only = ~pure & h.any(0)
        novel_by_task[c["task"]] += int(mixture_only.sum())
        bins = {
            "all": np.ones(len(bank), bool),
            "single": single,
            "pair": ~single,
            "same token": family == 1,
            "same layer": family == 2,
            "different token and layer": family == 3,
        }
        for a, ta in [("near time", dt <= 2), ("far time", dt > 2)]:
            for b, lb in [("near layer", dl <= 8), ("far layer", dl > 8)]:
                bins[a + " / " + b] = (family == 3) & ta & lb
        for a, idx in [
            ("0-15", l < 16),
            ("16-31", (l >= 16) & (l < 32)),
            ("32-47", (l >= 32) & (l < 48)),
            ("48-62", l >= 48),
        ]:
            bins["single layers " + a] = single & idx
        for a, idx in [
            ("0", p == 0),
            ("1-2", (p >= 1) & (p <= 2)),
            ("3-5", (p >= 3) & (p <= 5)),
            ("6+", p >= 6),
        ]:
            bins["single lookback " + a] = single & idx
        for a, idx in [("layer gap 1-8", dl <= 8), ("layer gap 9+", dl > 8)]:
            bins["same token / " + a] = (family == 1) & idx
        for a, idx in [("token gap 1-2", dt <= 2), ("token gap 3+", dt > 2)]:
            bins["same layer / " + a] = (family == 2) & idx
        for name, b in bins.items():
            n = int(b.sum())
            anyhit = h[b].any(0)
            summary[name].append(
                (
                    c["task"],
                    n,
                    float(h[b].mean()) if n else np.nan,
                    float((h[b] & ~ep[b]).mean()) if n else np.nan,
                    float(anyhit.mean()),
                    int(anyhit.sum()),
                    int((mixture_only & anyhit).sum()),
                )
            )
        for t in range(h.shape[1]):
            success = site_ids[h[single, t]]
            if len(success) >= 2:
                cluster.append(
                    dict(
                        index=i,
                        task=c["task"],
                        target=list(c["labels"])[t],
                        nt=h.shape[1],
                        successful_states=len(success),
                        token_gap=gap(success // 63),
                        layer_gap=gap(success % 63),
                        ref_token_gap=gap(site_ids // 63),
                        ref_layer_gap=gap(site_ids % 63),
                    )
                )
    rows = []
    for name, obs in summary.items():
        tasks = sorted({s[0] for s in obs})

        def macro(col):
            return 100 * np.mean(
                [np.nanmean([s[col] for s in obs if s[0] == task]) for task in tasks]
            )

        rows.append(
            dict(
                group=name,
                mean_candidates=round(np.mean([x[1] for x in obs]), 2),
                candidate_target_hit_pct=round(macro(2), 5),
                hit_with_neither_endpoint_hitting_pct=round(macro(3), 5),
                oracle_recall10=round(macro(4), 5),
                targets_hit=sum(s[5] for s in obs),
                of_26_pair_only_targets=sum(s[6] for s in obs),
            )
        )
    write("positions.csv", rows)
    write("single-hit-distances.csv", cluster)
    print("pair only by task", dict(novel_by_task))
    print(
        "locations",
        len(cluster),
        "target-weighted means",
        *[
            round(np.mean([r[k] for r in cluster]), 3)
            for k in ["token_gap", "ref_token_gap", "layer_gap", "ref_layer_gap"]
        ],
    )
    for r in rows:
        print(*r.values(), sep=" | ")


if __name__ == "__main__":
    main()

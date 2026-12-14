"""Matched comparisons within a prompt and target; give each eligible target equal weight."""

from collections import defaultdict
import numpy as np
from positions import CASES, INPUT, OUT, unpack, write


def main():
    comparisons = defaultdict(list)
    sampled = defaultdict(list)
    for i, c in enumerate(CASES):
        with np.load(INPUT / f"{i:03d}.npz") as f:
            bank, h = f["bank"], f["hits"]
        with np.load(OUT / "prompts" / f"{i:03d}.npz") as f:
            d = {k: f[k] for k in f.files}
        single, p, q, l, m, dt, dl, family = unpack(bank)
        # Same mixture family, broad endpoint distances, mean depth band and
        # recency of the newer endpoint. This removes coarse geometry effects.
        strata = np.ravel_multi_index(
            (
                family,
                (dt > 2).astype(int),
                (dl > 8).astype(int),
                ((l + m) // 2) // 16,
                np.digitize(p, [1, 3, 6]),
            ),
            (4, 2, 2, 4, 4),
        )
        singles = np.empty((single.sum(), h.shape[1]), bool)
        singles[bank[single, 0]] = h[single]
        ephit = singles[bank[:, 0]] | singles[bank[:, 1].clip(min=0)]
        for basis in ("residual", "jpp"):
            cs = d[basis]
            assert np.isfinite(cs[~single]).all()
            for t, target in enumerate(h.T):
                n = int(d["samples"][t])
                if n:
                    sampled[basis].append((i, t, n, *d[basis + "_cluster"][t]))
                for group, reg in [
                    ("all pairs", ~single),
                    ("neither endpoint hits", ~single & ~ephit[:, t]),
                    ("26 pair-only targets", ~single & ~singles[:, t].any()),
                ]:
                    pos = reg & target
                    neg = reg & ~target
                    if not pos.any() or not neg.any():
                        continue
                    n_neg = np.bincount(strata[neg], minlength=256)
                    sum_neg = np.bincount(strata[neg], weights=cs[neg], minlength=256)
                    pos = pos & (n_neg[strata] > 0)
                    if pos.any():
                        ref = (sum_neg / np.maximum(n_neg, 1))[strata[pos]]
                        comparisons[basis, group].append(
                            (
                                i,
                                t,
                                int(pos.sum()),
                                float(cs[pos].mean()),
                                float(ref.mean()),
                            )
                        )
    rows = []
    for (basis, group), obs in list(comparisons.items()) + [
        ((k, "same-target readouts with disjoint contributors"), v)
        for k, v in sampled.items()
    ]:
        arr = np.array(obs)
        # Cluster bootstrap by prompt, keeping each eligible target equally weighted.
        rng = np.random.default_rng(2731)
        ids = np.unique(arr[:, 0].astype(int))
        dif = arr[:, 3] - arr[:, 4]
        sums = np.bincount(arr[:, 0].astype(int), weights=dif, minlength=len(CASES))[
            ids
        ]
        counts = np.bincount(arr[:, 0].astype(int), minlength=len(CASES))[ids]
        draw = rng.integers(0, len(ids), (3000, len(ids)))
        boot = sums[draw].sum(1) / counts[draw].sum(1)
        rows.append(
            dict(
                basis=basis,
                comparison=group,
                targets=len(obs),
                prompts=len(ids),
                mean_hit_cosine=round(arr[:, 3].mean(), 5),
                mean_control_cosine=round(arr[:, 4].mean(), 5),
                delta=round(dif.mean(), 5),
                low=round(np.quantile(boot, 0.025), 5),
                high=round(np.quantile(boot, 0.975), 5),
            )
        )
    write("cosine-comparisons.csv", rows)
    for r in rows:
        print(*r.values(), sep=" | ")


if __name__ == "__main__":
    main()

"""Inspect lag sensitivity from the saved lists. No new projections or searches."""

from pathlib import Path
import json
import numpy as np
from report import ARMS, OUT, write


def inspect(kind):
    folder = OUT / kind
    live = OUT.parent / "live-kv-v1" / kind / "readout"
    rows = []
    stats = np.zeros((2, 5), dtype=np.int64)
    groups = {}
    for path in sorted((folder / "prompts").glob("*.npz")):
        with np.load(path) as z, np.load(live / path.name) as old:
            xyz = z["coords"].astype(int)
            assert np.array_equal(xyz[:993], old["coords"])
            assert np.array_equal(z["ids"], old["ids"].reshape(-1))
            assert z["targets"].tolist() == old["labels"].tolist()
            a, b = old["jpp_top10"][7:], z["top10"]
            x, y = old["jpp_ranks"][7:], z["ranks"][0]
            groups.setdefault(str(z["task"]), []).append(
                np.array(
                    [
                        np.mean((x <= 10).any(0)),
                        np.mean((y[:993] <= 10).any(0)),
                        np.mean((y <= 10).any(0)),
                    ]
                )
            )
            pos = {tuple(u): i for i, u in enumerate(xyz)}
            for s in [0, 1]:
                # In the old live reader lag 1 was the current token, so old lag 2
                # has the same physical position as new lag 1, when both were drawn.
                index = np.array([pos.get((i, j, t - s), -1) for i, j, t in xyz[:993]])
                use = index >= 0
                take = index[use]
                stats[s] += [
                    len(take),
                    (a[use, 0] == b[0, take, 0]).sum(),
                    (a[use] == b[0, take]).all(1).sum(),
                    x[use].size,
                    ((x[use] <= 10) != (y[take] <= 10)).sum(),
                ]
            # Hold both layers fixed and change the prior position. Count common
            # IDs over all unordered pairs of lists within each (i,j) group.
            _, group, count = np.unique(
                xyz[:, :2], axis=0, return_inverse=True, return_counts=True
            )
            pairs = sum(count * (count - 1) // 2)
            assert pairs > 0
            for arm, method in enumerate(ARMS):
                ids = b[arm].astype(np.int64)
                assert ids.max() < 1000000 and ids.min() >= 0
                assert np.all(np.diff(np.sort(ids, axis=1), axis=1) > 0)
                codes = group.reshape(-1, 1) * 1000000 + ids
                counts = np.unique(codes, return_counts=True)[1]
                shared = (counts * (counts - 1) // 2).sum() / pairs
                rows.append(
                    dict(
                        method=method,
                        item=str(z["item"]),
                        task=str(z["task"]),
                        n_pairs=pairs,
                        mean_common_ids=shared,
                        unique_ids=len(np.unique(ids)),
                    )
                )
    write(folder / "lag-sensitivity.csv", rows)
    details = dict(
        macro_legacy993_corrected993_corrected1000=(
            100 * np.mean([np.mean(v, 0) for v in groups.values()], 0)
        ).tolist(),
        legacy_comparison_columns=[
            "pairs",
            "same_top1",
            "same_top10_in_order",
            "pair_target_count",
            "different_hit",
        ],
        same_lag_index=stats[0].tolist(),
        same_physical_position=stats[1].tolist(),
    )
    for arm in ARMS:
        subset = [r for r in rows if r["method"] == arm]
        details[arm] = dict(
            mean_common_out_of_10=float(
                np.mean([r["mean_common_ids"] for r in subset])
            ),
            mean_unique_ids=float(np.mean([r["unique_ids"] for r in subset])),
        )
    print(kind, details)
    (folder / "lag-audit.json").write_text(json.dumps(details, indent=2) + "\n")


if __name__ == "__main__":
    for model in ("qwen", "olmo"):
        inspect(model)

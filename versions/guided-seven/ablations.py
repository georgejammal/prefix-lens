"""Summarize exact target ranks from the saved seven-layer candidate searches."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def best(*ranks):
    return min(int(values.min()) for values in ranks if values.size)


def target_rows(meta, archive):
    coords = archive["coords"]
    lag = meta["cutoff_position"] - coords[:, 0]
    pairs = archive["pairs"]
    time_pairs = archive["prefix_pairs"]
    left, right = pairs[time_pairs].T
    same = coords[left, 1] == coords[right, 1]
    for column, target in enumerate(meta["labels"]):
        singles = archive["single_ranks"][:, column]
        pair_ranks = archive["pair_ranks"][:, column]
        current = singles[lag == 0]
        ranks = {"baseline": best(current), "prefix_single": best(singles)}
        # Each of these full searches had its own beam and candidate budget.
        for mode, sites in [
            ("current", lag == 0),
            ("near", lag <= 4),
            ("prefix", lag >= 0),
        ]:
            larger = [archive[f"{mode}_{column}_{k}_ranks"] for k in range(3, 7)]
            ranks[mode] = best(
                singles[sites], pair_ranks[archive[f"{mode}_pairs"]], *larger
            )
        # Exhaustive pairs make the depth and lag comparisons independent of beam pruning.
        # Keep the same current-only baseline in every pair comparison.
        for distance in (1, 2, 4, 8, 16):
            ranks[f"pair_lag_{distance}"] = best(
                current, pair_ranks[time_pairs[lag[left] <= distance]]
            )
        for name, indices in [
            ("pair_same", time_pairs[same]),
            ("pair_cross", time_pairs[~same]),
            ("pair_any", time_pairs),
        ]:
            ranks[name] = best(current, pair_ranks[indices])
        # Conditional on the scored prefix beam: changing this mask does not refit the beam.
        families = [(pairs[time_pairs], pair_ranks[time_pairs])]
        for k in range(3, 7):
            families.append(
                (
                    archive[f"prefix_{column}_{k}_groups"],
                    archive[f"prefix_{column}_{k}_ranks"],
                )
            )
        for distance in (1, 2, 4, 8, 16):
            ranks[f"prefix_lag_{distance}"] = best(
                singles[lag <= distance],
                *(
                    values[(lag[group] <= distance).all(axis=1)]
                    for group, values in families
                ),
            )
        for topology in ("same", "cross"):
            eligible = [singles]
            for group, values in families:
                depths = coords[group, 1]
                one_layer = (depths == depths[:, :1]).all(axis=1)
                eligible.append(values[one_layer if topology == "same" else ~one_layer])
            ranks[f"prefix_{topology}"] = best(*eligible)
        yield dict(
            model=meta["model"],
            task=meta["task"],
            item=meta["item"],
            target=target,
            **ranks,
        )


def main(source, output):
    rows = []
    for model in ("qwen", "olmo"):
        for path in sorted((source / model).glob("*.npz")):
            with np.load(path, allow_pickle=False) as archive:
                meta = json.loads(archive["meta"].item())
                assert meta["model"] == model and len(meta["layers"]) == 7
                rows.extend(target_rows(meta, archive))
    if not rows:
        raise ValueError(f"No candidate archives under {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.candidates, args.output)

"""Score component readouts with the same vocabulary, target variants and 63 opportunities as J++."""

import json
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from depth_common import BANK, ROOT, make_decoder
from ha_score import rank_batch

SRC = ROOT / "artifacts/component-readouts-v1"
DEST = ROOT / "results/component-readouts-v1"
NAMES = (
    "J++",
    "block input",
    "mixer write",
    "pre-MLP residual",
    "MLP write",
    "sum of writes",
    "double MLP write",
    "double mixer write",
    "subtract mixer write",
    "shuffled MLP boost",
    "shuffled mixer boost",
)
ELIGIBLE = NAMES[:9]


# Separate residual, token mixer, MLP and combined outputs before transport. The
# component runs use their own baselines.


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def macro(frame):
    per_item = frame.groupby(level=["task", "item"]).mean()
    return per_item.groupby(level="task").mean().mean()


def interval(frame, method):
    delta = frame[method] - frame["J++"]
    rng = np.random.default_rng(47)
    draws = []
    for _, group in delta.groupby(level="task"):
        vals = group.to_numpy()
        draws.append(
            vals[rng.integers(len(vals), size=(10000, len(vals)))].mean(axis=1)
        )
    return (100 * np.quantile(np.mean(draws, axis=0), [0.025, 0.975])).tolist()


def main():
    assert (SRC / "done").is_file()
    DEST.mkdir(parents=True, exist_ok=True)
    cache = [
        (split, load(path))
        for split in ("fit", "eval")
        for path in sorted(SRC.glob(split + "-*.pt"))
    ]
    keys, pairs, token_sets, owners, unspoken = [], [], [], [], []
    for split, chunk in cache:
        assert chunk["parts"] == ("input", "mixer", "middle", "mlp", "output")
        for key, labels, prefix, next_id in zip(
            chunk["keys"],
            chunk["labels"],
            chunk["prefixes"],
            chunk["next_ids"],
            strict=True,
        ):
            idx = len(keys)
            keys.append((split, *key))
            for label, ids in labels.items():
                pairs.append((split, *key, label))
                owners.append(idx)
                token_sets.append(ids)
                unspoken.append(set(ids).isdisjoint([*prefix, next_id]))
    assert (
        len(keys) == len(set(k[1:] for k in keys)) == 409
        and sum(k[0] == "fit" for k in keys) == 80
    )
    frame = pd.DataFrame(pairs, columns=["split", "task", "item", "intermediate"])
    frame["absent_from_prefix_and_greedy_next"] = unspoken
    owner = torch.tensor(owners, device="cuda")
    width = max(map(len, token_sets))
    targets = torch.tensor(
        [v + [v[0]] * (width - len(v)) for v in token_sets], device="cuda"
    )
    decode, spec = make_decoder()
    excluded = torch.tensor(spec["excluded"], device="cuda")
    assert all(set(v).difference(spec["excluded"]) for v in token_sets)
    pp = hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
        local_files_only=True,
    )
    maps = load(pp)["parameters"]["jacobians"]
    # Within each task and split, fix a label-independent derangement with seed 47.
    perm = np.arange(len(keys))
    rng = np.random.default_rng(47)
    for _, group in pd.DataFrame(keys, columns=["split", "task", "item"]).groupby(
        ["split", "task"]
    ):
        order = rng.permutation(group.index)
        assert len(order) > 1
        perm[order] = np.roll(order, 1)
    perm = torch.tensor(perm, device="cuda")
    for layer in range(63):
        dest = DEST / f"ranks-{layer:02d}.npz"
        if dest.is_file():
            continue
        x, mixer, middle, mlp, out = torch.cat(
            [chunk["components"][:, layer] for _, chunk in cache], dim=1
        ).to("cuda", torch.float32)
        variants = (
            out,
            x,
            mixer,
            middle,
            mlp,
            mixer + mlp,
            out + mlp,
            out + mixer,
            out - mixer,
            out + mlp[perm],
            out + mixer[perm],
        )
        matrix = maps[layer].to("cuda", torch.float32)
        ranks = []
        for hidden in variants:
            z = hidden @ matrix.T
            chunks = []
            for i in range(0, len(keys), 32):
                keep = (owner >= i) & (owner < i + 32)
                chunks.append(
                    rank_batch(
                        decode, z[i : i + 32], excluded, owner[keep] - i, targets[keep]
                    )
                )
            ranks.append(np.concatenate(chunks))
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ranks=np.stack(ranks))
        tmp.replace(dest)
        print("scored", layer, flush=True)
    ranks = np.stack([np.load(DEST / f"ranks-{l:02d}.npz")["ranks"] for l in range(63)])
    held = frame.split.eq("eval").to_numpy()
    prior_pairs = frame.loc[held, ["task", "item", "intermediate"]].to_numpy(dtype=str)
    reference = {}
    agreement = {}
    for name in ("J++", "Logit", "Tuned"):
        with np.load(ROOT / "results/depth-grid" / (name + ".npz")) as data:
            assert np.array_equal(data["pairs"], prior_pairs)
            real = data["points"][:, 0] == "real"
            assert data["points"][real, 1].astype(int).tolist() == list(range(63))
            previous = data["ranks"][real]
            reference[name] = previous.min(axis=0)
            if name == "J++":
                for k in (5, 10):
                    agreement[k] = float(
                        ((previous <= k) == (ranks[:, 0, :][:, held] <= k)).mean()
                    )
                    if agreement[k] < 0.99:
                        raise ValueError(
                            f"J++ replay at k={k}, agreement={agreement[k]}"
                        )
    best = ranks.min(axis=0)
    raw_index = pd.MultiIndex.from_frame(frame[["task", "item", "intermediate"]])
    result = {
        "model": "Qwen/Qwen3.6-27B",
        "fit_items": 80,
        "held_out_items": 329,
        "baseline_layer_hit_agreement": agreement,
        "scores": {},
    }
    for k in (5, 10):
        hits = pd.DataFrame(best.T <= k, columns=NAMES, index=raw_index)
        fit = macro(hits.loc[~held])
        winner = max(ELIGIBLE, key=fit.get)
        test = hits.loc[held].copy()
        for method in ("Logit", "Tuned"):
            test[method] = reference[method] <= k
        by_subset = {}
        for subset, mask in (
            ("all", np.ones(held.sum(), dtype=bool)),
            ("absent_from_prefix_and_greedy_next", np.asarray(unspoken)[held]),
        ):
            selected = test.loc[mask]
            per_item = selected.groupby(level=["task", "item"]).mean()
            scores = (100 * macro(selected)).to_dict()
            by_subset[subset] = dict(
                items=len(per_item),
                targets=len(selected),
                tasks=per_item.index.get_level_values("task").nunique(),
                recall_pct=scores,
                delta_pp=scores[winner] - scores["J++"],
                paired_ci95_pp=interval(per_item, winner),
            )
        result["scores"][k] = dict(
            fit_selected=winner,
            fit_recall_pct=(100 * fit).to_dict(),
            held_out=by_subset,
        )
    frame.to_csv(DEST / "targets.csv", index=False)
    temp = DEST / "summary.tmp"
    temp.write_text(json.dumps(result, indent=2))
    temp.replace(DEST / "summary.json")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        main()

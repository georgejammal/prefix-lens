"""Fit on intermediate-concept ranks. The inference API receives only activations."""

from collections import Counter
from pathlib import Path
import numpy as np
import torch
from common import save
from screen import commit
from representation import signature

HERE = Path(__file__).resolve().parent


def base_layers(n):
    return np.linspace(0, n - 1, 31, dtype=int)


def contexts(folder, blocks):
    from workspace_lens.routing.router import ActivationRouterCollection

    model = ActivationRouterCollection.load(str(folder / "router.pt"))
    assert (
        sorted(model.layer_routers_L_dict) == list(blocks) and model.num_clusters == 8
    )

    def assign(states):
        return np.array(
            [model.assign(states[j : j + 1], int(j)).item() for j in blocks], np.int16
        )

    return assign


def fit(folder, cases, blocks):
    """Convert dev ranks into anonymous utility columns. Exclude targets present verbatim."""
    assign = contexts(folder, blocks)
    files = [folder / "fit" / f"{i:03d}.npz" for i in range(len(cases))]
    train_id = signature(HERE / "select_heads.py", folder / "router.pt", *files)
    tags = ["mapped_pair", "mapped_mix", "native_pair", "native_mix", "mapped_state"]
    ranks = {k: [] for k in tags}
    tasks = []
    routes = []
    count = []
    fit_sig = set()
    for i, (case, path) in enumerate(zip(cases, files)):
        with np.load(path) as z:
            assert (
                int(z["index"]),
                str(z["task"]),
                str(z["item"]),
                z["targets"].tolist(),
            ) == (i, case["task"], case["item"], list(case["labels"]))
            fit_sig.add(str(z["signature"]))
            assert z["min_cos"].min() > 0.98
            keep = np.array(
                [
                    not set(ids).intersection(case["ids"])
                    for ids in case["labels"].values()
                ]
            )
            if not keep.any():
                continue
            tasks.append(case["task"])
            count.append(int(keep.sum()))
            routes.append(assign(torch.from_numpy(z["state"])))
            for k in tags:
                a = z[k][..., keep]
                if k.endswith("pair"):
                    a = a.min(2)
                ranks[k].append(a)
    assert len(fit_sig) == 1
    freq = Counter(tasks)
    weights = np.concatenate(
        [np.full(n, 1 / (len(freq) * freq[t] * n)) for t, n in zip(tasks, count)]
    )
    assert np.isclose(weights.sum(), 1) and len(freq) == 5
    data = dict(
        blocks=blocks,
        train_id=train_id,
        weights=weights,
        route=np.repeat(routes, count, axis=0),
        **{k: np.concatenate(a, axis=-1) for k, a in ranks.items()},
    )
    commit(folder / "selector.npz", **data)
    result = Selector(data)
    plan = dict(
        blocks=list(blocks),
        heads=result.H,
        seed=0,
        source=fit_sig.pop(),
        train_id=train_id,
        fit_prompts=len(cases),
        used_prompts=len(tasks),
        used_targets=len(weights),
        base_layers=base_layers(len(data["mapped_state"])).tolist(),
        training_counts={
            j: np.bincount(np.array(routes)[:, i], minlength=8).tolist()
            for i, j in enumerate(blocks)
        },
        fixed_heads={
            k: [[int(blocks[x // result.H]), int(x % result.H)] for x in a]
            for k, a in result.fixed.items()
        },
    )
    save(folder / "plan.json", plan)
    print("FROZEN", train_id, len(tasks), len(weights), flush=True)
    return assign, result


def greedy(rank, w, k, baseline=None):
    """Maximize weighted additional coverage. Break ties by rank improvement, then total hits and index."""
    hits = (rank <= 10).astype(float)
    soft = np.minimum(1.0, 10.0 / rank)
    covered = (
        np.zeros(rank.shape[1])
        if baseline is None
        else np.minimum(1.0, 10.0 / baseline)
    )
    total = (w * hits).sum(1)
    h = w * hits
    result = []
    alive = np.ones(len(rank), bool)
    for _ in range(k):
        gain = h @ (covered < 1).astype(float)
        best = np.flatnonzero(alive & (gain >= gain[alive].max() - 1e-12))
        if len(best) > 1:
            v = (w[best] * np.maximum(soft[best] - covered, 0)).sum(1)
            best = best[v >= v.max() - 1e-12]
        j = best[total[best].argmax()]
        result.append(j)
        covered = np.maximum(covered, soft[j])
        alive[j] = False
    return np.array(result, dtype=np.int32)


class Selector:
    def __init__(self, data):
        self.weights = data["weights"]
        self.route = data["route"]
        self.blocks = np.array(data["blocks"])
        self.H = data["mapped_pair"].shape[1]
        self.K = self.H * len(self.blocks)
        self.r = {
            k: data[k].reshape(self.K, -1)
            for k in ("mapped_pair", "mapped_mix", "native_pair", "native_mix")
        }
        assert all(r.min() > 0 for r in self.r.values())
        self.base = data["mapped_state"][base_layers(len(data["mapped_state"]))].min(0)
        w = np.broadcast_to(self.weights, (self.K, len(self.weights)))
        self.fixed = {
            "fixed_pair": greedy(self.r["mapped_pair"], w, 32),
            "fixed_mix": greedy(self.r["mapped_mix"], w, 64),
            "fixed_plus": greedy(self.r["mapped_pair"], w, 16, self.base),
        }

    def select(self, context, strength, impact, index):
        # Same-cluster examples receive unit weight. Pool other clusters with weight 1/8.
        w = (1 + 7 * (self.route.T == context[:, None])) * self.weights
        w = np.repeat(w / w.sum(1, keepdims=True), self.H, axis=0)
        e = int((self.blocks < 5).sum()) * self.H
        assert e >= 16
        # No access to tokens, vocabulary scores, benchmark task or targets.
        return {
            **self.fixed,
            "ctx_pair": greedy(self.r["mapped_pair"], w, 32),
            "ctx_mix": greedy(self.r["mapped_mix"], w, 64),
            "ctx_plus": greedy(self.r["mapped_pair"], w, 16, self.base),
            "native_pair": greedy(self.r["native_pair"], w, 32),
            "native_mix": greedy(self.r["native_mix"], w, 64),
            "early": greedy(self.r["mapped_pair"][:e], w[:e], 16),
            "random": np.random.default_rng(index).permutation(self.K)[:32],
            "strength": np.argsort(-strength.ravel(), kind="stable")[:32],
            "impact": np.argsort(-impact.ravel(), kind="stable")[:32],
        }

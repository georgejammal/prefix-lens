from itertools import combinations
from time import perf_counter

import numpy as np
import torch

# Separate temporal, spatial and joint mixtures and vary the maximum arity from one to
# six.


def sums(cache, groups):
    ids = torch.as_tensor(groups, device=cache.device)
    out = cache.index_select(0, ids[:, 0])
    for column in range(1, ids.size(1)):
        out.add_(cache.index_select(0, ids[:, column]))
    return out


class Ranker:
    def __init__(self, cache, labels):
        self.cache = cache
        self.form_ids = [
            torch.tensor(sorted(set(forms)), device=cache.device)
            for forms in labels.values()
        ]
        self.vocab = torch.arange(cache.shape[1], device=cache.device)
        self.top_sets = {}
        self.memo = [dict() for _ in labels]
        self.reused = self.scored = 0
        self.scan = None
        if cache.is_cuda:
            from fused_ranks import scan

            self.scan = scan

    def extensions_ranks(self, groups, col):
        memo = self.memo[col]
        missing = [g for g in groups if g not in memo]
        self.scored += len(missing)
        self.reused += len(groups) - len(missing)
        if missing:
            values = self.ranks(missing, [col])[:, 0]
            memo.update(zip(missing, values, strict=True))
        return np.fromiter((memo[g] for g in groups), dtype=np.int32, count=len(groups))

    def ranks(self, groups, columns):
        if not groups:
            return np.empty((0, len(columns)), dtype=np.int32)
        if self.scan is not None and len(columns) == 1:
            forms = self.form_ids[columns[0]]
            batches = [
                self.scan(self.cache, groups[j : j + 512], forms)
                for j in range(0, len(groups), 512)
            ]
            return torch.cat(batches).cpu().numpy()[:, None]
        output = []
        for start in range(0, len(groups), 32):
            values = sums(self.cache, groups[start : start + 32])
            block = []
            for column in columns:
                forms = self.form_ids[column]
                best, slot = values.index_select(1, forms).max(1, keepdim=True)
                higher = values > best
                tied_before = (values == best) & (self.vocab < forms[slot])
                block.append(1 + (higher | tied_before).sum(1, dtype=torch.int32))
            output.append(torch.stack(block, 1).cpu().numpy())
        return np.concatenate(output)

    def beam(self, groups, ranks):
        if not groups:
            return []
        # Recipe ID is a deterministic tie-breaker. Distinct top-ten sets preserve diversity.
        order = sorted(range(len(groups)), key=lambda i: (int(ranks[i]), groups[i]))
        keep, seen = [], set()
        for start in range(0, len(order), 8):
            candidates = [groups[i] for i in order[start : start + 8]]
            missing = [g for g in candidates if g not in self.top_sets]
            if missing:
                values = sums(self.cache, missing)
                v, ids = values.topk(min(11, values.size(1)), dim=1)
                tied = v[:, 9] == v[:, 10]
                top = ids[:, :10].clone()
                if tied.any():
                    top[tied] = values[tied].argsort(
                        dim=1, descending=True, stable=True
                    )[:, :10]
                for g, tokens in zip(missing, top.tolist(), strict=True):
                    self.top_sets[g] = tuple(sorted(tokens))
            for g in candidates:
                signature = self.top_sets[g]
                if signature not in seen:
                    keep.append(g)
                    seen.add(signature)
                    if len(keep) == 4:
                        return keep
        return keep


def extensions(parents, past):
    return sorted(
        {
            tuple(sorted((*group, i)))
            for group in parents
            for i in past
            if i not in group
        }
    )


def pack(groups, size):
    return np.asarray(groups, dtype=np.int16).reshape(-1, size)


def evaluate(
    cache,
    coords,
    last,
    labels,
    modes=("current", "near", "far", "prefix"),
    timing=None,
    previous_singles=None,
):
    """Return exact target ranks for each evaluated candidate, plus beam decisions."""
    assert len(coords) < 32767
    now = [i for i, (pos, _) in enumerate(coords) if pos == last]
    past = [i for i, (pos, _) in enumerate(coords) if pos < last]
    near = [i for i in past if last - coords[i][0] <= 4]
    far = set(past) - set(near)
    pools = {"current": now, "near": near, "far": past, "prefix": past}
    ranker = Ranker(cache, labels)
    cols = list(range(len(labels)))
    singles = [(i,) for i in range(len(coords))]
    pairs = list(combinations(now, 2)) if "current" in modes else []
    if any(mode != "current" for mode in modes):
        pairs.extend((a, b) for a in past for b in now)
    t0 = perf_counter()
    offset = 0 if previous_singles is None else len(previous_singles)
    added = ranker.ranks(singles[offset:], cols)
    single_ranks = (
        added if previous_singles is None else np.concatenate((previous_singles, added))
    )
    arrays = {
        "coords": pack(coords, 2),
        "single_ranks": single_ranks,
        "pairs": pack(pairs, 2),
        "pair_ranks": ranker.ranks(pairs, cols),
    }
    if timing is not None:
        timing["shared_singles_pairs_s"] = perf_counter() - t0
    for mode in modes:
        pool = pools[mode]
        start_mode = perf_counter()
        if mode == "current":
            allowed = set(now)
        elif mode == "far":
            allowed = far
        else:
            allowed = set(pool)
        pair_indices = [j for j, (a, b) in enumerate(pairs) if a in allowed]
        arrays[f"{mode}_pairs"] = np.asarray(pair_indices, dtype=np.int32)
        pair_groups = [pairs[j] for j in pair_indices]
        for col in cols:
            groups = pair_groups
            ranks = arrays["pair_ranks"][pair_indices, col]
            for arity in range(2, 6):
                start_stage = perf_counter()
                parents = ranker.beam(groups, ranks)
                key = f"{mode}_{col}_{arity}"
                arrays[key + "_beam"] = pack(parents, arity)
                arrays[key + "_beam_top10"] = np.asarray(
                    [ranker.top_sets[g] for g in parents], dtype=np.int32
                ).reshape(-1, 10)
                groups = extensions(parents, pool)
                ranks = ranker.extensions_ranks(groups, col)
                key = f"{mode}_{col}_{arity + 1}"
                arrays[key + "_groups"] = pack(groups, arity + 1)
                arrays[key + "_ranks"] = ranks
                if timing is not None:
                    stage = f"{mode}_size{arity + 1}_s"
                    timing[stage] = (
                        timing.get(stage, 0.0) + perf_counter() - start_stage
                    )
        if timing is not None:
            timing[mode + "_expansion_s"] = perf_counter() - start_mode
    if timing is not None:
        timing.update(
            extension_ranks_computed=ranker.scored, extension_ranks_reused=ranker.reused
        )
    return arrays

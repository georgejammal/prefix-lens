"""Rank annotated intermediate tokens across single states and equal-weight mixtures."""

from itertools import combinations

import numpy as np
import torch


# Restore the seven-layer target-guided beam search with early stopping at an exact rank
# of one. Its frozen vocabulary mask belongs to this version.


def sums(cache, groups):
    """FP32 sums and means induce the same vocabulary order for a fixed tuple."""
    ids = torch.as_tensor(groups, device=cache.device)
    out = cache.index_select(0, ids[:, 0])
    for column in range(1, ids.size(1)):
        out.add_(cache.index_select(0, ids[:, column]))
    return out


class Ranker:
    def __init__(self, cache, labels):
        self.cache = cache
        # This historical reader knows the target. Its search path can change
        # when the requested concept changes on an otherwise identical prompt.
        self.form_ids = [
            torch.tensor(sorted(set(forms)), device=cache.device)
            for forms in labels.values()
        ]
        self.vocab = torch.arange(cache.shape[1], device=cache.device)
        self.top_sets = {}
        self.memo = [{} for _ in labels]
        self.scan = None
        if cache.is_cuda:
            from fused_ranks import scan

            self.scan = scan

    def extensions_ranks(self, groups, col):
        memo = self.memo[col]
        missing = [g for g in groups if g not in memo]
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


def search_prefix(cache, coords, forms, *, early_stop=True):
    """Return the winning readout for one target in a position-major prefix cache."""
    if not coords or len(coords) != len(cache) or not len(forms):
        raise ValueError("Expected one coordinate per score row and a nonempty target")
    last = coords[-1][0]
    past = [i for i, (pos, _) in enumerate(coords) if pos < last]
    now = [i for i, (pos, _) in enumerate(coords) if pos == last]
    ranker = Ranker(cache, {"target": forms})
    groups = [(i,) for i in range(len(coords))]
    best_rank = float("inf")
    candidates = 0
    for size in range(1, 7):
        ranks = ranker.ranks(groups, [0])[:, 0]
        candidates += len(groups)
        # The first minimum wins within a round. Earlier rounds win equal ranks.
        index = int(ranks.argmin())
        if ranks[index] < best_rank:
            best_rank = int(ranks[index])
            best_group = groups[index]
        # A later, larger mixture cannot beat a completed rank-one round.
        if size == 6 or (early_stop and best_rank == 1):
            break
        if size == 1:
            groups = [(a, b) for a in past for b in now]
        else:
            groups = extensions(ranker.beam(groups, ranks), past)
        if not groups:
            break
    return {
        "rank": best_rank,
        "sites": [coords[i] for i in best_group],
        "weights": [1 / len(best_group)] * len(best_group),
        "candidates": candidates,
    }


def evaluate(cache, coords, last, labels, modes=("current", "near", "far", "prefix")):
    """Return exact target ranks for each evaluated candidate, plus beam decisions."""
    assert len(coords) < 32767
    now = [i for i, (pos, _) in enumerate(coords) if pos == last]
    past = [i for i, (pos, _) in enumerate(coords) if pos < last]
    near = [i for i in past if last - coords[i][0] <= 4]
    far = set(past) - set(near)
    # Far pairs require a lag of at least five; later extensions allow any earlier site.
    pools = {"current": now, "near": near, "far": past, "prefix": past}
    ranker = Ranker(cache, labels)
    cols = list(range(len(labels)))
    singles = [(i,) for i in range(len(coords))]
    pairs = list(combinations(now, 2)) if "current" in modes else []
    if any(mode != "current" for mode in modes):
        pairs.extend((a, b) for a in past for b in now)
    single_ranks = ranker.ranks(singles, cols)
    arrays = {
        "coords": pack(coords, 2),
        "single_ranks": single_ranks,
        "pairs": pack(pairs, 2),
        "pair_ranks": ranker.ranks(pairs, cols),
    }
    # Within each arm, keep four distinct top-ten signatures per target and arity.
    for mode in modes:
        pool = pools[mode]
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
    return arrays

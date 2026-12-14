"""Three nested searches. Source coordinates are (token position, layer)."""

from itertools import combinations

import numpy as np
import torch


# Use a supplied intermediate to guide low-rank search over depth and token position.
# Each target may follow a different path.


def families(coords, anchors, last):
    single = [(i,) for i in range(len(coords))]
    past = [i for i, (t, _) in enumerate(coords) if t < last]
    now = [i for i, (t, l) in enumerate(coords) if t == last and l in anchors]
    active = past + now
    local = [
        (a, b)
        for a, b in combinations(active, 2)
        if abs(coords[a][0] - coords[b][0]) <= 4
    ]
    anchored = [(a, b) for a in past for b in now]
    distant = [(a, b) for a, b in anchored if last - coords[a][0] > 4]
    return single, local, distant, anchored, past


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

    def ranks(self, groups, columns):
        if not groups:
            return np.empty((0, len(columns)), dtype=np.int32)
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


def best(groups, ranks, old=None):
    if not groups:
        return old
    i = int(ranks.argmin())
    new = (int(ranks[i]), groups[i])
    return new if old is None or new[0] < old[0] else old


def evaluate(cache, coords, anchors, last, labels):
    assert len(coords) == len(set(coords)) == len(cache)
    singles, local, distant, anchored, past = families(coords, anchors, last)
    ranker = Ranker(cache, labels)
    columns = list(range(len(labels)))
    single_ranks = ranker.ranks(singles, columns)
    local_ranks = ranker.ranks(local, columns)
    distant_ranks = ranker.ranks(distant, columns)
    pair_ranks = dict(
        zip(local + distant, np.concatenate((local_ranks, distant_ranks)), strict=True)
    )
    n1 = len(singles) + len(local)
    n2 = n1 + len(distant)
    output = {}
    for col, word in enumerate(labels):
        raw = best(singles, single_ranks[:, col])
        v1 = best(local, local_ranks[:, col], raw)
        v2 = best(distant, distant_ranks[:, col], v1)
        beam = ranker.beam(anchored, [pair_ranks[g][col] for g in anchored])
        triples = extensions(beam, past)
        r3 = ranker.ranks(triples, [col])[:, 0]
        quads = extensions(ranker.beam(triples, r3), past)
        r4 = ranker.ranks(quads, [col])[:, 0]
        v3 = best(quads, r4, best(triples, r3, v2))
        result = {}
        for name, (rank, recipe), budget in [
            ("single", raw, len(singles)),
            ("v1", v1, n1),
            ("v2", v2, n2),
            ("v3", v3, n2 + len(triples) + len(quads)),
        ]:
            result[name] = dict(
                rank=rank, sources=[coords[i] for i in recipe], readouts=budget
            )
        output[word] = result
    return output

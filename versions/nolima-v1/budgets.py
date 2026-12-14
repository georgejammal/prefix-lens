"""Nested draws. The initial 10k are exactly the established sampling bank."""

import numpy as np
from reader import sample

BUDGETS = tuple(range(10000, 70001, 10000))


def extended(n, blocks, length, index):
    initial = sample(n, blocks, length, index, budget=10007)
    shape = (n, len(blocks), length - 1)
    assert len(initial) == 10000 and np.prod(shape) >= 70000
    flat = np.ravel_multi_index(
        (initial[:, 0], np.searchsorted(blocks, initial[:, 1]), initial[:, 2] - 1),
        shape,
    )
    # The rest are uniform among the remaining triples, with a separate seed.
    ok = np.ones(np.prod(shape), dtype=bool)
    ok[flat] = False
    more = np.random.default_rng(2026121308 + index).choice(
        np.flatnonzero(ok), 60000, replace=False
    )
    assert not np.any(~ok[more]) and len(np.unique(more)) == 60000
    a, b, c = np.unravel_index(more, shape)
    return np.vstack([initial, np.column_stack([a, np.asarray(blocks)[b], c + 1])])

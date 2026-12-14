"""Fixed full-attention blocks. Sample both layers and a strictly earlier token."""

import numpy as np

LAYERS = {"qwen": list(range(7, 63, 8)), "olmo": list(range(3, 31, 4))}
BUDGET = 1000
SEED = 2026121207


# Restrict both sources to seven full-attention layers. Deduplicate draws when a short
# prompt exhausts the pool.


def draw(kind, length, index):
    chosen = np.array(LAYERS[kind], dtype=np.int32)
    assert len(chosen) == 7 and length > 1
    shape = (7, 7, length - 1)
    count = int(np.prod(shape))
    rng = np.random.default_rng(SEED + index)
    # Follow the existing without-replacement order. Restart only after
    # exhausting the entire population. Later cycles are pure cache hits.
    cycles = []
    remaining = BUDGET
    while remaining:
        order = rng.choice(count, min(count, 10000), replace=False)[:remaining]
        cycles.append(order)
        remaining -= len(order)
    order = np.concatenate(cycles)
    unique = min(BUDGET, count)
    a, b, t = np.unravel_index(order[:unique], shape)
    coords = np.column_stack((chosen[a], chosen[b], t + 1))
    if unique == BUDGET:
        inverse = np.arange(unique)
    else:
        lookup = np.empty(count, dtype=np.int32)
        lookup[order[:unique]] = np.arange(unique)
        inverse = lookup[order]
    assert len(inverse) == BUDGET and np.array_equal(order[:unique][inverse], order)
    return coords.astype(np.int32), inverse.astype(np.int32)

"""Target-free readout coordinates. A lag of zero denotes the current token."""

import numpy as np

SEED = 2026121207
BUDGET = 1000
COLUMNS = (
    "current_layer",
    "query_layer",
    "key_layer",
    "value_layer",
    "key_lag",
    "value_lag",
)


# Vary position and layer geometry, repeat seeds, and measure overlap across candidate
# sets.


def draw(n, blocks, length, index, repeat=0):
    """All variants are chosen using layer counts, prefix length and a fixed seed only."""
    blocks = np.asarray(blocks, dtype=int)
    seed = SEED + index + repeat * 1000000
    rng = np.random.default_rng(seed)
    past = length - 1
    pool = n * len(blocks) * past
    # Exactly reproduce the original 1,000-pair random order.
    order = rng.choice(pool, min(10000, pool), replace=False)
    if len(order) < pool:
        order = np.r_[order, rng.permutation(np.setdiff1d(np.arange(pool), order))]
    i, b, d = np.unravel_index(order, (n, len(blocks), past))
    j = blocks[b]
    d = d + 1
    arms = {}

    def add(name, cols):
        x = np.column_stack(np.broadcast_arrays(*cols))[:BUDGET].astype(np.int16)
        assert x.shape[1] == 6 and 0 < len(x) <= BUDGET
        arms[name] = x

    def tied(name, sel):
        k = np.flatnonzero(sel)[:BUDGET]
        add(name, (i[k], j[k], j[k], j[k], d[k], d[k]))

    tied("native", i >= 0)
    tied("kv_same_as_i", j == i)
    tied("kv_below_i", j < i)
    tied("kv_above_i", j > i)
    tied("nearest_below_i", (j < i) & (b == np.searchsorted(blocks, i) - 1))
    tied("nearest_above_i", (j > i) & (b == np.searchsorted(blocks, i, side="right")))
    # Restrict the query to an interior block so that both neighbors exist.
    interior = (b > 0) & (b + 1 < len(blocks))
    tied("native_interior", interior)
    base = np.flatnonzero(interior)[:BUDGET]
    left, right = blocks[b[base] - 1], blocks[b[base] + 1]
    ii, jj, dd = i[base], j[base], d[base]

    def other(lag):
        return (lag - 1 + rng.integers(1, past, size=len(lag))) % past + 1

    alt = other(dd)
    # Hold left residual, query, gate, output head and J++ map fixed within this group.
    for name, k, v in [
        ("k_prev", left, jj),
        ("k_next", right, jj),
        ("v_prev", jj, left),
        ("v_next", jj, right),
        ("kv_prev", left, left),
        ("kv_next", right, right),
        ("k_prev_v_next", left, right),
        ("k_next_v_prev", right, left),
    ]:
        add(name, (ii, jj, k, v, dd, dd))
        if name in ("k_prev_v_next", "k_next_v_prev"):
            add(name + "_different_tokens", (ii, jj, k, v, dd, alt))
            add(name + "_current_k", (ii, jj, k, v, 0, dd))
            add(name + "_current_v", (ii, jj, k, v, dd, 0))
    # Unrestricted layer order, same-layer position ablations.
    a, q, h, lag = i[:BUDGET], j[:BUDGET], b[:BUDGET], d[:BUDGET]
    different = other(lag)
    add("different_tokens", (a, q, q, q, lag, different))
    add("current_k", (a, q, q, q, 0, lag))
    add("current_v", (a, q, q, q, lag, 0))
    # One of K and V may be one token away, rather than a random earlier position.
    near = np.flatnonzero(d > 1)[:BUDGET]
    add("k_earlier_by_one", (i[near], j[near], j[near], j[near], d[near], d[near] - 1))
    add("v_earlier_by_one", (i[near], j[near], j[near], j[near], d[near] - 1, d[near]))
    # Include both keys and values at the current position (no repeated draws).
    unique = rng.permutation(n * len(blocks))
    ia, ja = np.unravel_index(unique, (n, len(blocks)))
    jq = blocks[ja]
    add("both_current", (ia, jq, jq, jq, 0, 0))
    mid = (ja > 0) & (ja + 1 < len(blocks))
    for tag, sign in [("k_prev_v_next", 1), ("k_next_v_prev", -1)]:
        add(
            "both_current_" + tag,
            (ia[mid], jq[mid], blocks[ja[mid] - sign], blocks[ja[mid] + sign], 0, 0),
        )
    # A 1,000-draw current-only treatment with arbitrarily distant split K and V.
    for sign, label in [(1, "k_lower"), (-1, "v_lower")]:
        rows = []
        for pos in range(1, len(blocks) - 1):
            low, high = np.meshgrid(blocks[:pos], blocks[pos + 1 :], indexing="ij")
            low, high = low.ravel(), high.ravel()
            if sign == -1:
                low, high = high, low
            rows.append(np.column_stack([np.full(len(low), blocks[pos]), low, high]))
        layer_triples = np.concatenate(rows)
        z = rng.choice(n * len(layer_triples), BUDGET, replace=False)
        x, bq = divmod(z, len(layer_triples))
        ql, kl, vl = layer_triples[bq].T
        add("both_current_distant_" + label, (x, ql, kl, vl, 0, 0))
    # i is itself the query layer. Sample all admissible position pairs up to budget.
    triples = (len(blocks) - 2) * past * (past - 1)
    z = rng.choice(triples, min(BUDGET, triples), replace=False)
    ob, lag1, lag2 = np.unravel_index(z, (len(blocks) - 2, past, past - 1))
    lag2 = lag2 + (lag2 >= lag1) + 1
    lag1 = lag1 + 1
    center = blocks[ob + 1]
    add("i_query_different_tokens", (center, center, center, center, lag1, lag2))
    for tag, sign in [("k_prev_v_next", 1), ("k_next_v_prev", -1)]:
        add(
            "i_query_" + tag,
            (center, center, blocks[ob + 1 - sign], blocks[ob + 1 + sign], lag1, lag2),
        )
    # Earlier key and later value from arbitrary distances on either side of the query.
    lo = blocks[rng.integers(0, b[base])]
    hi = blocks[rng.integers(b[base] + 1, len(blocks))]
    for tag, k, v in [("k_lower", lo, hi), ("v_lower", hi, lo)]:
        add("distant_" + tag, (ii, jj, k, v, dd, dd))
        add("distant_" + tag + "_different_tokens", (ii, jj, k, v, dd, alt))
    # Keep the native Q/K product and transport a value from a different depth.
    v = blocks[(h + rng.integers(1, len(blocks), size=len(h))) % len(blocks)]
    add("random_v", (a, q, q, v, lag, lag))
    add("random_v_different_tokens", (a, q, q, v, lag, different))
    add("random_k", (a, q, v, q, lag, lag))
    add("random_k_different_tokens", (a, q, v, q, lag, different))
    # Allow current-position mass in an otherwise ordinary pool.
    z = rng.choice(n * len(blocks) * length, BUDGET, replace=False)
    a, bi, lag = np.unravel_index(z, (n, len(blocks), length))
    q = blocks[bi]
    add("include_current", (a, q, q, q, lag, lag))
    return arms


def bank(arms):
    # Preserve the native 1,000 as the first rows; deduplicate all shared projections.
    lengths = np.array([len(x) for x in arms.values()], dtype=int)
    block = np.concatenate(list(arms.values()))
    unique, first, rev = np.unique(
        block, axis=0, return_index=True, return_inverse=True
    )
    order = np.argsort(first)
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    packed = unique[order]
    ids = remap[rev.reshape(-1)]
    ids = np.split(ids, np.cumsum(lengths)[:-1])
    assert np.array_equal(packed[:BUDGET], arms["native"])
    assert all(len(x) == len(np.unique(x)) for x in ids)
    return packed, np.stack(
        [np.pad(x, (0, BUDGET - len(x)), constant_values=-1) for x in ids]
    ).astype(np.int32)

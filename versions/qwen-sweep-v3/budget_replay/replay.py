"""Replay Qwen's frozen candidate pools with two distinct inference budgets."""

import argparse
import ctypes
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULT = HERE.parents[2] / "outputs" / "qwen-sweep-v3"
CACHE = RESULT / "budget-cache"
SOURCE = RESULT / "all-targets.npz"
BUDGET = RESULT / "projection-list-budgets"
BUDGET.mkdir(exist_ok=True)
LIB = ctypes.CDLL(str(HERE / "coverage.so"))
IP = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
BP = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
LIB.replay_coverage.argtypes = [ctypes.c_int, ctypes.c_int, IP, IP, IP, IP, BP, BP]
LIB.replay_coverage.restype = ctypes.c_int


def replay_one(i, reference, signature):
    with np.load(CACHE / f"{i:03d}.npz") as a:
        assert int(a["index"]) == i and str(a["signature"]) == signature
        words, ranks, orders, pools = (
            a[k] for k in ("top10", "ranks", "orders", "pools")
        )
        n_vocab = int(words.max()) + 1
        priority = np.random.default_rng(int(a["seed"])).permutation(len(words))
    # Rebuild the identical label-independent uniform order, including ties for coverage.
    tail = pools[:, 7:]
    key = np.where(tail >= 0, priority[tail], len(words))
    tail = np.take_along_axis(tail, key.argsort(axis=1, kind="stable"), axis=1)
    ids = np.column_stack((pools[:, :7], tail)).astype(np.int32)
    assert np.array_equal(ids[:, :100], orders[:, 0])
    n = (ids >= 0).sum(1).astype(np.int32)
    masks = np.array((ranks <= 10) @ (1 << np.arange(ranks.shape[1])), dtype=np.uint8)
    q = np.empty((len(pools), 25, 10), np.uint8)
    error = LIB.replay_coverage(
        len(pools), n_vocab, ids, n, words, np.ascontiguousarray(orders[:, 1]), masks, q
    )
    if error:
        raise ValueError(
            f"Prompt {i}, pool {error - 1}: full-coverage ordering disagrees with saved ranks"
        )
    selected = np.where(orders >= 0, masks[orders], 0).astype(np.uint8)
    cheap = np.bitwise_or.accumulate(selected, axis=2)[:, :, 9::10]
    bits = 1 << np.arange(ranks.shape[1])
    replay = np.stack((cheap[:, 0], q[:, -1], cheap[:, 2]), axis=1)[:, :, [0, 2, 4, 9]]
    assert np.array_equal((replay.reshape(-1, 1) & bits) > 0, reference)
    assert np.array_equal(cheap[:, 1], q[:, -1])
    # At equal projection and list caps coverage returns every projected candidate.
    assert np.array_equal(np.diagonal(q[:, :10, :], axis1=1, axis2=2), cheap[:, 0, :])
    assert np.array_equal(np.bitwise_or.accumulate(q, axis=2), q)
    return cheap[:, [0, 2]].copy(), q


def main(workers):
    with np.load(SOURCE) as a:
        ranks, targets, grid, pool_sizes, sig = (
            a[k] for k in ("ranks", "targets", "grid", "pool_size", "signature")
        )
    first = grid[1:].reshape(271, 3, 4, 6)[:, 0, 0, :4]
    by_prompt = targets[:, 0].astype(int)
    tasks = targets[:, 1]
    task_names, prompt_counts = np.unique(
        tasks[np.unique(by_prompt, return_index=True)[1]], return_counts=True
    )
    sizes = np.bincount(by_prompt)
    cheap = np.zeros((271, 2, 10))
    coverage = np.zeros((271, 25, 10))

    def one(i):
        return replay_one(i, ranks[1:, by_prompt == i] <= 10, str(sig))

    popcount = np.array([int(x).bit_count() for x in range(256)], np.uint8)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, (r1, r2) in enumerate(ex.map(one, range(len(sizes)))):
            task = tasks[np.searchsorted(by_prompt, i)]
            w = 100 / (
                len(task_names) * dict(zip(task_names, prompt_counts))[task] * sizes[i]
            )
            cheap += w * popcount[r1]
            coverage += w * popcount[r2]
            if (i + 1) % 50 == 0:
                print(f"Checked {i + 1} of {len(sizes)} prompts", flush=True)
    assert abs(coverage[:, -1, -1].max() - 82.51594746716698) < 1e-8
    np.savez_compressed(
        BUDGET / "scores.npz",
        cheap=cheap,
        coverage=coverage,
        settings=first,
        pool_size=pool_sizes[1::12],
        signature=sig,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args().workers)

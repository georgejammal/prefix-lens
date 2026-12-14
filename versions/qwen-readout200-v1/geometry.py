"""Materialize the 200-list geometry policies and a same-coordinate KV/residual control."""

import numpy as np
import torch
from shared import (
    CASES,
    HERE,
    OUT,
    exists,
    grade,
    make_vectors,
    previous,
    save_set,
    setup,
    signature,
    transported_states,
)


@torch.inference_mode()
def main():
    folder = OUT / "geometry"
    folder.mkdir(parents=True, exist_ok=True)
    from hashlib import sha256

    pathsel = HERE / "geometry-picks.npz"
    sig = sha256(signature(__file__).encode() + pathsel.read_bytes()).hexdigest()
    with np.load(pathsel) as f:
        names = f["names"].tolist()
        chosen = f["index"]
    print("LOADING", torch.cuda.get_device_name(), flush=True)
    model, maps, mask = setup()
    for i, c in enumerate(CASES):
        path = folder / f"{i:03d}.npz"
        if exists(path, sig):
            continue
        with np.load(
            previous.ROOT / "results/qwen-prefix-oracle-v1/prompts" / path.name
        ) as f:
            assert str(f["item"]) == c["item"]
            bank = f["bank"]
            oracle = f["hits"]
        selected = {"geometry/" + n: bank[ix] for n, ix in zip(names, chosen[i])}
        with np.load(OUT / "kv" / path.name) as f:
            for n in ["uniform", "fit80", "fit80_by_lag", "farthest_first"]:
                idx = f["names"].tolist().index("kv/" + n)
                a, b, lag = f["keys_" + str(idx)].T
                selected["matched_residual/" + n] = np.c_[
                    a, np.where(lag > 0, lag * 63 + b, -1)
                ]
        union, back = np.unique(
            np.stack(list(selected.values())).reshape(-1, 2),
            axis=0,
            return_inverse=True,
        )
        z = transported_states(i, c, maps)
        lst, h = grade(model, mask, make_vectors(z, union), c["labels"])
        records = {
            n: (v, lst[ix], h[ix])
            for (n, v), ix in zip(selected.items(), back.reshape(len(selected), 200))
        }
        for n, ix in zip(names, chosen[i]):
            assert np.array_equal(records["geometry/" + n][2], oracle[ix])
        save_set(path, c, records, sig)
        if i % 60 == 0:
            print("GEOMETRY CHECKPOINT", i + 1, flush=True)
    print("COMPLETE GEOMETRY", len(CASES), flush=True)


if __name__ == "__main__":
    main()

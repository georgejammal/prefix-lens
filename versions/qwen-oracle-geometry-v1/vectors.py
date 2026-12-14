"""Summarize Qwen residual and transported cosine geometry without unembedding."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen-prefix100-v1"))
from worker import previous
from search import make_vectors

OUT = previous.ROOT / "results" / HERE.name


# Measure where hits occur, how they cluster, and which distances might select
# informative states without a target.


def point_pairs(pos, bank, rng):
    # Sample uniformly from ordered, distinct successful readouts before rejecting
    # pairs that share an endpoint; cap each target's influence in the summary.
    n = len(pos)
    if n <= 1:
        return np.empty((0, 2), dtype=int)
    if n <= 65:
        a, b = np.triu_indices(n, 1)
    else:
        a = rng.integers(0, n, 8192)
        b = rng.integers(0, n, 8192)
    x, y = pos[a], pos[b]
    ax, bx = bank[x].T
    ay, by = bank[y].T
    keep = (ax != ay) & (ax != by) & (bx != ay) & ((bx < 0) | (bx != by)) & (x != y)
    pair = np.stack([x[keep], y[keep]], axis=1)
    if len(pair) > 256:
        pair = pair[rng.choice(len(pair), 256, replace=False)]
    return pair


def get_pairs(bank, hits, index):
    a, b = bank.T
    family = np.where(
        b < 0, 0, np.where(a // 63 == b // 63, 1, np.where(a % 63 == b % 63, 2, 3))
    )
    rng = np.random.default_rng(20261212 + index)
    examples = []
    for target in hits.T:
        pp = point_pairs(np.flatnonzero(target), bank, rng)
        pair = []
        controls = []
        for left, right in pp:
            # Match the comparison readout to the positive one's construction
            # (single, same-token pair, same-layer pair, or joint).
            cmp = np.flatnonzero((family == family[right]) & ~target)
            if not len(cmp):
                continue
            for k in rng.choice(cmp, min(20, len(cmp)), replace=False):
                u, v = bank[k]
                l, m = bank[left]
                if u == l or u == m or v == l or (m >= 0 and v == m):
                    continue
                pair.append((left, right))
                controls.append((left, k))
                break
        examples.append(
            (
                np.asarray(pair, dtype=int).reshape(-1, 2),
                np.asarray(controls, dtype=int).reshape(-1, 2),
            )
        )
    return examples


def cosines(z, bank, pairs):
    unit = normalize(z, dim=1)
    gram = (unit @ unit.T).clamp(-1, 1)
    ids = torch.as_tensor(bank, device=z.device).long()
    endpoints = gram[ids[:, 0], ids[:, 1]].cpu().numpy()
    endpoints[bank[:, 1] < 0] = np.nan
    mixed = normalize(make_vectors(z, bank), dim=1)
    means = []
    for pair, control in pairs:
        av = []
        for rows in (pair, control):
            if len(rows):
                p = torch.as_tensor(rows, device=z.device)
                av.append(float((mixed[p[:, 0]] * mixed[p[:, 1]]).sum(1).mean()))
            else:
                av.append(np.nan)
        means.append(av)
    return endpoints, np.asarray(means)


@torch.inference_mode()
def main():
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    cases = json.loads((previous.HERE / "qwen.json").read_text())
    out = OUT / "prompts"
    out.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print("LOADING", torch.cuda.get_device_name(), flush=True)
    _, maps, _ = previous.params()
    print("READY", sig, flush=True)
    for i, c in enumerate(cases):
        path = out / f"{i:03d}.npz"
        if path.is_file():
            with np.load(path) as f:
                assert str(f["signature"]) == sig
            continue
        raw = torch.load(
            previous.SOURCE / f"{i:03d}.pt",
            weights_only=True,
            mmap=True,
            map_location="cpu",
        )
        assert (
            raw["ids"] == c["ids"]
            and raw["revision"] == previous.REV
            and raw["index"] == i
        )
        states = (
            torch.cat([raw["current"][:, None], raw["past"].flip(1)], dim=1)
            .float()
            .cuda()
        )
        z = torch.bmm(states, maps.transpose(1, 2))
        with np.load(
            previous.ROOT / "results/qwen-prefix-oracle-v1/prompts" / f"{i:03d}.npz"
        ) as f:
            assert f["targets"].tolist() == list(c["labels"]) and int(f["index"]) == i
            bank = f["bank"].astype(np.int32)
            hits = f["hits"]
        pairs = get_pairs(bank, hits, i)
        data = {}
        for name, s in [("residual", states), ("jpp", z)]:
            data[name], data[name + "_cluster"] = cosines(
                s.transpose(0, 1).contiguous().flatten(0, 1), bank, pairs
            )
        previous.commit(
            path,
            index=i,
            signature=sig,
            samples=np.asarray([len(x) for x, _ in pairs]),
            **data,
        )
        if i % 50 == 0:
            print("CHECKPOINT", i + 1, flush=True)
    print("COMPLETE", len(cases), flush=True)


if __name__ == "__main__":
    main()

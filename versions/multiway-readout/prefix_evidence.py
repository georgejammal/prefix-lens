"""Full-prefix J++ evidence using multiple layers and distinct token positions."""

import argparse
import hashlib

import numpy as np
import torch
from capture_prefix import DEPTHS
from depth_common import make_decoder
from evidence import top_ids
from fit_mixtures import normalize
from huggingface_hub import hf_hub_download
from prepare import DATA, OUT
from sweep_profiles import PREFIX_FAMILIES
from workspace_lens.utils import load_lens_file


# Compare sampled pairs, triples and larger recipes with learned single-list pooling and
# unions. Several budgets are intentionally much larger than those of the KV reader.


def choices(uid, S, device):
    seed = int.from_bytes(
        hashlib.sha256(("prefix-v1/" + uid).encode()).digest()[:8], "little"
    )
    rng = np.random.default_rng(seed)
    recipes = {}
    for k in (2, 3, 4, 8):
        layers = np.stack(
            [rng.choice(len(DEPTHS), k, replace=False) for _ in range(1024)]
        )
        tokens = rng.integers(0, S - 1, (1024, k))
        tokens[:, 0] = S - 1
        if S > 6:
            tokens[:, 1] = rng.integers(0, S - 5, 1024)
        weights = rng.dirichlet(np.full(k, 1.0), size=1024).astype("f")
        weights[::3] = 1 / k
        recipes[k] = (
            torch.tensor(layers, device=device),
            torch.tensor(tokens, device=device),
            torch.tensor(weights, device=device),
        )
    return recipes


@torch.inference_mode()
def main(shard, nshards):
    bank = DATA / "prefix"
    assert (bank / "done").exists()
    out = OUT / "prefix-evidence"
    out.mkdir(exist_ok=True)
    path = hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
        local_files_only=True,
    )
    lens = load_lens_file(path, hf_model_name="Qwen/Qwen3.6-27B")
    kernels = {l: lens.jacobians_L_dict_FN[l].cuda() for l in DEPTHS}
    del lens
    decode, spec = make_decoder()
    excluded = torch.tensor(spec["excluded"], device="cuda")
    center = torch.load(DATA / "fit-center.pt", map_location="cpu", weights_only=True)[
        DEPTHS, 0
    ].cuda()
    for file in sorted(bank.glob("batch-*.pt"))[shard::nshards]:
        batch = torch.load(file, map_location="cpu", weights_only=True)
        assert batch["depths"] == DEPTHS
        for uid, raw in zip(batch["uids"], batch["states"]):
            dest = out / f"{uid}.npz"
            if dest.exists():
                continue
            z = torch.stack(
                [h.cuda().float() @ kernels[l].T for l, h in zip(DEPTHS, raw)]
            )
            old = torch.load(
                DATA / "transported" / f"{uid}.pt",
                map_location="cpu",
                weights_only=True,
            )[DEPTHS, 0].cuda()
            agreement = (
                torch.nn.functional.cosine_similarity(z[:, -1], old, dim=-1)
                .min()
                .item()
            )
            assert agreement > 0.95, (uid, agreement)
            z[:, -1] = old
            norm = normalize(z)
            centered = normalize(z - center[:, None])
            recipes = choices(uid, z.size(1), z.device)

            def views(name):
                if name == "prefix_real":
                    return z[:, :-1].reshape(-1, 5120)
                if name == "prefix_center":
                    return centered[:, :-1].reshape(-1, 5120)
                if name == "prefix_change":
                    return (norm[:, 1:] - 0.65 * norm[:, :-1]).reshape(-1, 5120)
                k = 4 if name == "far_center4" else int(name[3:])
                layer, token, w = recipes[k]
                h = centered if name == "far_center4" else norm
                return (h[layer, token] * w[:, :, None]).sum(1)

            summary = []
            num = []
            for name in PREFIX_FAMILIES:
                vectors = views(name)
                outputs = []
                for h in vectors.split(96):
                    scores = decode(h)
                    assert torch.isfinite(scores).all()
                    scores.index_fill_(-1, excluded, -torch.inf)
                    outputs.append(top_ids(scores).cpu().numpy())
                ids = np.concatenate(outputs)
                num.append(len(ids))
                vocab = scores.size(-1)
                ranks = np.full(vocab, 65, dtype=np.uint8)
                np.minimum.at(ranks, ids, np.arange(1, 65, dtype=np.uint8)[None, :])
                votes = np.bincount(ids[:, :10].ravel(), minlength=vocab).astype(
                    np.uint16
                )
                support = np.bincount(ids.ravel(), minlength=vocab).astype(np.uint16)
                summary.append((ranks, votes, support))
            keep = np.flatnonzero(np.minimum.reduce([s[0] for s in summary]) <= 64)
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                uid=uid,
                ids=keep.astype(np.int32),
                families=PREFIX_FAMILIES,
                counts=num,
                cosine=agreement,
                best=np.stack([s[0][keep] for s in summary]),
                v10=np.stack([s[1][keep] for s in summary]),
                v64=np.stack([s[2][keep] for s in summary]),
            )
            tmp.replace(dest)
        print("Completed prefix batch", file.stem, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("shard", type=int)
    p.add_argument("shards", type=int)
    args = p.parse_args()
    main(args.shard, args.shards)

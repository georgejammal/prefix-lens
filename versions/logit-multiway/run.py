"""Replay the fixed row 4 and 5 searches directly on cached raw residual states."""

import argparse
from functools import lru_cache
from itertools import islice
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

scripts = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(scripts / "olmo-multiway"))
from olmo_sweep import library, near_views, prefix_views, score_views
from olmo_prefix import PREFIX, PREFIX_DEPTHS as OLMO_DEPTHS, archive as olmo_archive
from od_common import decoder as olmo_decoder
from capture_prefix import DEPTHS as QWEN_DEPTHS
from depth_common import BANK, ROOT, make_decoder
from sweep_profiles import NEAR_FAMILIES, PREFIX_FAMILIES

OUT = ROOT / "results/logit-multiway-v1"


# Repeat the recipe search in raw hidden space. Audit accepted targets that already occur
# in the prefix.


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def qwen_archive(split, shard=0, shards=1):
    paths = sorted((ROOT / "artifacts/hessian-all-v1").glob(f"{split}-*.pt"))
    start = 0
    for path in paths:
        batch = load(path)
        if split == "eval":
            baseline = load(BANK / path.name)
            assert list(map(tuple, baseline["header"]["item_keys"])) == list(
                map(tuple, batch["keys"])
            )
        for i, key in enumerate(batch["keys"]):
            if (start + i) % shards != shard:
                continue
            h = batch["h"][:63, i].float()
            if split == "eval":
                h = h.clone()
                h[:, 0] = torch.stack(
                    [baseline["residuals_L_dict_PN"][l][i] for l in range(63)]
                )
            yield tuple(key), batch["positions"][i], batch["labels"][i], h
        start += len(batch["keys"])


class QwenPrefixes:
    def __init__(self):
        run = ROOT / "prompt-selected-run"
        self.bank = ROOT / "artifacts/multiway-v1/prefix"
        visible = (run / "visible-prompts.json").read_bytes()
        assert (self.bank / "done").read_text().strip() == hashlib.sha256(
            visible
        ).hexdigest()
        cohorts = json.loads(visible)
        keys = json.loads((run / "cache-index.json").read_text())["released"]
        assert len(keys) == 329
        self.uids = {tuple(key): uid for uid, key in keys.items()}
        ordered = [
            row["uid"] for kind in ("fit", "fresh", "released") for row in cohorts[kind]
        ]
        self.location = {uid: divmod(i, 10) for i, uid in enumerate(ordered)}

    @lru_cache(maxsize=1)
    def batch(self, number):
        return load(self.bank / f"batch-{10 * number:03d}.pt")

    def get(self, key):
        uid = self.uids[key]
        number, slot = self.location[uid]
        batch = self.batch(number)
        assert batch["uids"][slot] == uid and batch["depths"] == QWEN_DEPTHS
        return uid, batch["states"][slot]


@torch.inference_mode()
def run(model, shard, shards):
    if model == "qwen":
        archive = qwen_archive
        prefixes = QwenPrefixes()
        decode, meta = make_decoder()
        layers, depths, sizes = 63, QWEN_DEPTHS, (80, 329)
    else:
        archive = olmo_archive
        decode, meta = olmo_decoder()
        layers, depths, sizes = 31, OLMO_DEPTHS, (54, 227)
    excluded = torch.tensor(meta["excluded"], device="cuda")
    recipes = {
        k: (torch.from_numpy(ix).cuda(), torch.from_numpy(w).cuda())
        for k, (ix, w) in library("row4", layer_count=layers).items()
    }
    fit = set()
    total = None
    for key, _, _, raw in archive("fit"):
        assert key not in fit
        fit.add(key)
        if total is None:
            total = torch.zeros_like(raw, dtype=torch.float64)
        total += raw
    assert len(fit) == sizes[0]
    center = (total / len(fit)).float().cuda()
    out = OUT / model
    out.mkdir(exist_ok=True, parents=True)
    completed = 0
    assigned = range(shard, sizes[1], shards)
    samples = (
        qwen_archive("eval", shard, shards)
        if model == "qwen"
        else islice(olmo_archive("eval"), shard, None, shards)
    )
    for i, (key, pos, labels, raw) in zip(assigned, samples, strict=True):
        dest = out / f"{i:03d}.npz"
        assert key not in fit
        if not dest.exists():
            if model == "qwen":
                uid, history = prefixes.get(key)
            else:
                uid = f"released-{i:03d}"
                batch = load(PREFIX / f"{i:03d}.pt")
                assert tuple(batch["key"]) == key and batch["depths"] == depths
                history = batch["h"]
            assert history.size(1) == pos + 1 and history.size(1) > 1, (
                uid,
                history.shape,
                pos,
            )
            near = raw.float().cuda()
            far = history.to(device="cuda", dtype=torch.float32, copy=True)
            cosine = (
                torch.nn.functional.cosine_similarity(
                    far[:, -1], near[depths, 0], dim=-1
                )
                .min()
                .item()
            )
            assert cosine > 0.95, (uid, cosine)
            far[:, -1] = near[depths, 0]
            # The J++ experiment's centering and mixing rules act in lens space.
            # For Logit Lens the map into that space is the identity.
            ranks = score_views(
                near_views(near, center, recipes), decode, excluded, labels
            )
            ranks.update(
                score_views(
                    prefix_views(uid, far, center[depths, 0]), decode, excluded, labels
                )
            )
            assert tuple(ranks) == NEAR_FAMILIES["row4"] + PREFIX_FAMILIES
            tmp = dest.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez_compressed(
                tmp,
                uid=uid,
                key=key,
                targets=list(labels),
                length=pos + 1,
                cosine=cosine,
                **ranks,
            )
            tmp.replace(dest)
        completed += 1
        if completed == 1 or completed % 10 == 0:
            print(model, shard, "completed", completed, "most recent", key, flush=True)
    assert completed == len(range(shard, sizes[1], shards))
    print("Complete", model, shard, completed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("qwen", "olmo"))
    parser.add_argument("shards", type=int)
    args = parser.parse_args()
    run(args.model, int(os.environ["SLURM_ARRAY_TASK_ID"]), args.shards)

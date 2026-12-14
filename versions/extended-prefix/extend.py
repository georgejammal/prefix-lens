"""Extend the frozen J++ full-prefix sweep in eight independently seeded batches."""

import argparse
from itertools import islice
import json
import os
from pathlib import Path
import sys

import torch
from huggingface_hub import hf_hub_download

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(PROJECT / d) for d in ("multiway-run", "olmo-multiway", "logit-multiway")
]
from capture_prefix import DEPTHS
from depth_common import make_decoder
from evidence import top_ids
from od_common import (
    DATA as OLMO_NEAR,
    decoder as olmo_decoder,
    matrices as olmo_matrices,
)
from olmo_prefix import PREFIX, PREFIX_DEPTHS, archive as olmo_archive
from olmo_sweep import prefix_views, transport
from run import QwenPrefixes
from workspace_lens.utils import load_lens_file

DATA = PROJECT / "artifacts/multiway-v1"
RUN = Path(__file__).resolve().parent
OUT = PROJECT / "results/extended-prefix-v1"


# Expand the visible positions and measure additional hits over the previously cached
# candidate set.


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True, mmap=True)


def init_qwen():
    p = hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
        local_files_only=True,
    )
    lens = load_lens_file(p, hf_model_name="Qwen/Qwen3.6-27B")
    kernels = [lens.jacobians_L_dict_FN[l].cuda() for l in DEPTHS]
    prefixes = QwenPrefixes()
    center = load(DATA / "fit-center.pt")[DEPTHS, 0].cuda()

    def states(m, _):
        uid, h = prefixes.get((m["task"], m["item"]))
        assert uid == m["uid"] and h.size(1) == m["length"]
        z = torch.stack(
            [
                block.cuda().float() @ matrix.T
                for block, matrix in zip(h, kernels, strict=True)
            ]
        )
        old = load(DATA / "transported" / f"{uid}.pt")[DEPTHS, 0].cuda()
        assert torch.nn.functional.cosine_similarity(z[:, -1], old, dim=-1).min() > 0.95
        z[:, -1] = old
        return z

    return states, center, make_decoder(), DATA.parent / "hessian-all-v1"


def init_olmo():
    lens = olmo_matrices()
    kernels = torch.stack([lens[l] for l in PREFIX_DEPTHS]).float().cuda()
    total = None
    count = 0
    for _, _, _, h in olmo_archive("fit"):
        z = transport(h[PREFIX_DEPTHS], kernels)
        if total is None:
            total = torch.zeros_like(z, dtype=torch.float64)
        total += z.double()
        count += 1
    assert count == 54
    center = (total / count).float()[:, 0]

    def states(m, h):
        p = load(PREFIX / f"{m['index']:03d}.pt")
        assert (
            tuple(p["key"]) == (m["task"], m["item"]) and p["depths"] == PREFIX_DEPTHS
        )
        assert len(p["ids"]) == m["length"] and p["cosine"] > 0.99
        z = transport(p["h"], kernels)
        z[:, -1] = transport(h[PREFIX_DEPTHS, :1], kernels)[:, 0]
        return z

    return states, center, olmo_decoder(), OLMO_NEAR


def hits(uid, z, center, decode, excluded, labels, chunk):
    # Exactly the old five random prefix families, with the fixed seed indexed by batch.
    found = torch.zeros(len(labels), dtype=torch.bool, device="cuda")
    forms = [torch.tensor(ids, device="cuda") for ids in labels.values()]
    for _, vectors in islice(prefix_views(uid, z, center), 3, None):
        assert len(vectors) == 1024
        for block in vectors.split(chunk):
            scores = decode(block)
            if not torch.isfinite(scores).all():
                raise FloatingPointError(uid)
            scores.index_fill_(1, excluded, -torch.inf)
            top = top_ids(scores)[:, :10]
            found |= torch.stack(
                [torch.isin(top, variants).any() for variants in forms]
            )
    return dict(zip(labels, found.tolist(), strict=True))


def save(dest, data):
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(dest)


@torch.inference_mode()
def run(model, shard, shards):
    cases = json.loads((RUN / f"{model}.json").read_text())
    tasks = [m["index"] for m in cases if not all(m["full"].values())]
    # Include a positive replay control on each worker, even for tasks with only misses.
    controls = [
        m["index"]
        for m in cases
        if all(m["full"].values()) and any(m["original_far"].values())
    ]
    assigned = set(tasks[shard::shards]) | {controls[shard]}
    states, center, (decode, meta), near = (
        init_qwen() if model == "qwen" else init_olmo()
    )
    excluded = torch.tensor(meta["excluded"], device="cuda")
    folder = OUT / model
    folder.mkdir(parents=True, exist_ok=True)
    index = 0
    done = set()
    for path in sorted(near.glob("eval-*.pt")):
        batch = load(path)
        for j, key in enumerate(batch["keys"]):
            i = index
            index += 1
            if i not in assigned:
                continue
            m = cases[i]
            labels = batch["labels"][j]
            assert i == m["index"] and tuple(key) == (m["task"], m["item"])
            assert (
                list(labels) == list(m["full"])
                and batch["positions"][j] + 1 == m["length"]
            )
            dest = folder / f"{i:03d}.json"
            if dest.exists():
                result = json.loads(dest.read_text())
                assert result["uid"] == m["uid"] and result["replayed"]
                if result["complete"]:
                    done.add(i)
                    continue
            z = states(m, batch["h"][:, j])

            def evaluate(seed):
                return hits(
                    seed,
                    z,
                    center,
                    decode,
                    excluded,
                    labels,
                    96 if model == "qwen" else 192,
                )

            original = evaluate(m["uid"])
            assert original == m["original_far"], (
                m["uid"],
                original,
                m["original_far"],
            )
            if not dest.exists():
                result = dict(
                    uid=m["uid"],
                    task=m["task"],
                    item=m["item"],
                    first={w: 0 if v else None for w, v in m["full"].items()},
                    complete=False,
                    replayed=True,
                    batches=0,
                )
            for b in range(result["batches"] + 1, 9):
                # Once every target has a top-ten witness, additional lists cannot change recall@10.
                if all(v is not None for v in result["first"].values()):
                    break
                observed = evaluate(f"{m['uid']}/extended-v1/{b}")
                for w, hit in observed.items():
                    if hit and result["first"][w] is None:
                        result["first"][w] = b
                result["batches"] = b
                save(dest, result)
            result["complete"] = True
            save(dest, result)
            done.add(i)
            print("complete", model, m["uid"], result["first"], flush=True)
    assert index == len(cases) and done == assigned


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=["qwen", "olmo"])
    p.add_argument("shards", type=int)
    args = p.parse_args()
    run(args.model, int(os.environ["SLURM_ARRAY_TASK_ID"]), args.shards)

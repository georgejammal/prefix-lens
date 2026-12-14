"""Score both lenses and both depth schedules from one frozen prefix capture."""

import argparse
import json
import os
from time import perf_counter
import socket
import numpy as np
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open
import torch
from torch.nn import functional as F
from od_common import matrices as olmo_matrices
from workspace_lens.utils import load_lens_file
from search import evaluate
from settings import CAPTURE, COUNT, N, RESULTS, REV, ROOT, RUN, STORAGE, schedules


def tensor(file, key):
    with safe_open(str(file), framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(device="cuda", dtype=torch.float32)


def weights(kind):
    if kind == "qwen":
        meta = json.loads((ROOT / "artifacts/depth-grid/decoder.json").read_text())
        assert meta["revision"] == REV[kind] and meta["norm_class"] == "Qwen3_5RMSNorm"
        head = tensor(meta["head_shard"], meta["head_key"])
        gain = 1 + tensor(meta["norm_shard"], meta["norm_key"])
        snap = hf_hub_download(
            "koayon/jpp-lenses",
            "qwen3.6-27b/lens.pt",
            revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
            local_files_only=True,
        )
        maps = load_lens_file(snap, hf_model_name=meta["model"]).jacobians_L_dict_FN
    else:
        folder = (
            ROOT / "hf/hub/models--allenai--Olmo-3-7B-Instruct/snapshots" / REV[kind]
        )
        idx = json.loads((folder / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        head = tensor(folder / idx["lm_head.weight"], "lm_head.weight")
        gain = tensor(folder / idx["model.norm.weight"], "model.norm.weight")
        maps = olmo_matrices()
        meta = json.loads((STORAGE / "olmo-depth-hessian-v1/metadata.json").read_text())
        assert meta["revision"] == REV[kind]
    assert sorted(maps) == list(range(N[kind])) and gain.shape == (head.size(1),)
    maps = {l: m.to(device="cuda", dtype=torch.float32) for l, m in maps.items()}
    return head, gain, maps, torch.tensor(meta["excluded"], device="cuda")


def project(blocks, depths, maps, head, gain, mask, verify=False):
    """Project new states once. Input is layer by position; cache rows are position by layer."""
    z = (
        torch.stack([h @ maps[l].T for l, h in zip(depths, blocks, strict=True)])
        if maps is not None
        else blocks
    )
    z = z.transpose(0, 1).reshape(-1, head.shape[1])
    z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-12)
    scores = F.linear(z * gain, head)
    if verify:
        direct = F.linear(((z[0] + z[-1]) * gain)[None], head)[0]
        torch.testing.assert_close(scores[0] + scores[-1], direct, rtol=2e-4, atol=2e-4)
        if not all(torch.isfinite(chunk).all() for chunk in scores.split(64)):
            raise FloatingPointError("nonfinite source scores")
    scores.index_fill_(1, mask, -torch.inf)
    return scores


def audit_scan():
    from fused_ranks import scan
    from search import sums

    gen = torch.Generator(device="cuda").manual_seed(137)
    for integer in (True, False):
        cache = torch.randn((16, 1303), generator=gen, device="cuda")
        if integer:
            cache.round_()
        cache[:, 2:5] = -torch.inf
        forms = torch.tensor([1, 18, 1000], device="cuda")
        for arity in range(1, 7):
            groups = [tuple(range(i, i + arity)) for i in range(8)]
            values = sums(cache, groups)
            best, slot = values[:, forms].max(1, keepdim=True)
            before = torch.arange(values.size(1), device="cuda") < forms[slot]
            ref = 1 + ((values > best) | ((values == best) & before)).sum(
                1, dtype=torch.int32
            )
            torch.testing.assert_close(scan(cache, groups, forms), ref, rtol=0, atol=0)


@torch.inference_mode()
def main(kind, schedule, shard, shards):
    torch.set_float32_matmul_precision("highest")
    n = N[kind]
    depths = schedules(n)[schedule]
    head, gain, maps, mask = weights(kind)
    audit_scan()
    cases = json.loads((RUN / f"{kind}.json").read_text())
    assert len(cases) == COUNT[kind]
    audited_lenses = set()
    for i in range(shard, len(cases), shards):
        path = CAPTURE / kind / f"{i:03d}.pt"
        r = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        assert (
            all(r[k] == v for k, v in cases[i].items()) and r["revision"] == REV[kind]
        )
        assert r["layers"] == list(range(n))
        assert r["labels"] and all(
            ids and set(ids).isdisjoint(mask.tolist()) for ids in r["labels"].values()
        )
        last = r["length"] - 1

        for lens in ("jpp", "logit"):
            dest = CAPTURE / "candidates" / kind / schedule / lens / f"{i:03d}.npz"
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if lens not in audited_lenses:
                sample = r["current"][depths, None].to(
                    device="cuda", dtype=torch.float32
                )
                project(
                    sample,
                    depths,
                    maps if lens == "jpp" else None,
                    head,
                    gain,
                    mask,
                    verify=True,
                )
                audited_lenses.add(lens)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            blocks = torch.cat(
                [r["past"][depths], r["current"][depths, None]], dim=1
            ).to(device="cuda", dtype=torch.float32)
            coords = [(p, l) for p in range(last + 1) for l in depths]
            scores = project(
                blocks,
                depths,
                maps if lens == "jpp" else None,
                head,
                gain,
                mask,
                verify=False,
            )
            torch.cuda.synchronize()
            projected = perf_counter()
            timing = {
                "cache_build_s": projected - start,
                "cached_sources": len(coords),
                "cache_bytes": scores.numel() * scores.element_size(),
                "gpu": torch.cuda.get_device_name(),
                "host": socket.gethostname(),
                "job": os.environ.get("SLURM_JOB_ID"),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
            }
            arrays = evaluate(scores, coords, last, r["labels"], timing=timing)
            torch.cuda.synchronize()
            end = perf_counter()
            timing.update(
                search_s=end - projected,
                total_s=end - start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            )
            del scores
            meta = dict(
                **cases[i],
                model=kind,
                schedule=schedule,
                lens=lens,
                layers=depths,
                revision=REV[kind],
                ids=r["ids"],
                labels=r["labels"],
                cutoff_position=last,
                timing=timing,
            )
            tmp = dest.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("wb") as f:
                np.savez_compressed(f, meta=json.dumps(meta), **arrays)
            tmp.replace(dest)
            print("saved", dest, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=N)
    p.add_argument("schedule", choices=("full", "seven"))
    p.add_argument("shards", type=int)
    args = p.parse_args()
    main(args.model, args.schedule, int(os.environ["SLURM_ARRAY_TASK_ID"]), args.shards)

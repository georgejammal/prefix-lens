"""Two restartable shards. Decode each distinct recipe exactly once per prompt."""

import hashlib
import importlib
import json
import os
import socket
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from design import SEED, L, plan, selectors
from jpp_eval import native_logits

HERE = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[1]
STORE = Path(__file__).resolve().parents[1] / "cache"
SOURCE = STORE / "readout-ablation-v2/qwen"
SAVE = STORE / HERE.name
REPORT = ROOT / "results" / HERE.name
REV = "1cda14dd71a3f47115850eb790f416f165da1cb5"
LENS = "237dab6ea0e611d964bf407f13ba1655f1a6ae43"
CHUNK = 192


def fingerprint():
    return hashlib.sha256(
        b"".join(
            (HERE / name).read_bytes()
            for name in (
                "design.py",
                "run.py",
                "jpp_eval.py",
                "qwen.json",
                "vocabulary-mask.json",
            )
        )
    ).hexdigest()


def commit(path, **fields):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez(f, **fields)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def atomic_json(path, obj):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def params():
    from huggingface_hub import hf_hub_download
    from jlens.hf import HFLensModel
    from safetensors import safe_open
    from workspace_lens.utils import load_lens_file

    meta = json.loads((ROOT / "artifacts/depth-grid/decoder.json").read_text())
    assert meta["revision"] == REV and meta["norm_class"] == "Qwen3_5RMSNorm"
    assert sorted(meta["excluded"]) == sorted(
        json.loads((HERE / "vocabulary-mask.json").read_text())["qwen"]
    )

    def tensor(part):
        with safe_open(meta[part + "_shard"], framework="pt", device="cpu") as f:
            return f.get_tensor(meta[part + "_key"]).to("cuda", torch.bfloat16)

    head = tensor("head")
    norm = getattr(importlib.import_module(meta["norm_module"]), meta["norm_class"])(
        head.shape[1], eps=meta["eps"]
    )
    norm.to(device="cuda", dtype=head.dtype).load_state_dict({"weight": tensor("norm")})
    # Reuse upstream unembed with the two real modules, without loading 27B weights.
    with torch.device("meta"):
        lm_head = torch.nn.Linear(head.shape[1], head.shape[0], bias=False)
    lm_head.weight = torch.nn.Parameter(head, requires_grad=False)

    class Decoder:
        unembed = HFLensModel.unembed
        _logit_softcap = None
        _final_norm = norm.eval()
        _lm_head = lm_head.eval()

    path = hf_hub_download(
        "koayon/jpp-lenses", "qwen3.6-27b/lens.pt", revision=LENS, local_files_only=True
    )
    lens = load_lens_file(path, hf_model_name=meta["model"])
    maps = lens.jacobians_L_dict_FN
    assert sorted(maps) == list(range(L)) and torch.cuda.is_bf16_supported()
    # Keep the FP32 transport matrices resident across every prompt on this worker.
    stack = torch.empty(
        (L, head.shape[1], head.shape[1]), device="cuda", dtype=torch.float32
    )
    for l in range(L):
        stack[l].copy_(maps[l])
    return Decoder(), stack, torch.tensor(meta["excluded"], device="cuda")


def transport(i, case, maps):
    src = torch.load(
        SOURCE / f"{i:03d}.pt", weights_only=True, mmap=True, map_location="cpu"
    )
    assert src["revision"] == REV and src["layers"] == list(range(L))
    for key in ("index", "item", "task", "ids"):
        assert src[key] == case[key], (i, key)
    assert {k: sorted(v) for k, v in src["labels"].items()} == {
        k: sorted(v) for k, v in case["labels"].items()
    }
    # Never look past the designated token. Save exactly the sites used by the grid.
    x = torch.cat(
        [src["current"][:, None].float(), src["past"][:, -8:].flip(1).float()], 1
    ).cuda()
    assert x.shape[:2] == (L, min(9, len(case["ids"])))
    z = torch.bmm(x, maps.transpose(1, 2)).transpose(0, 1).contiguous()
    if not torch.isfinite(z).all():
        raise ValueError(f"nonfinite transport for prompt {i}")
    return z.flatten(0, 1)


def vectors(z, recipes):
    # Singles stay raw for vanilla native decoding. Normalize each mixed source
    # independently before taking the unweighted mean in the shared final basis.
    scaled = z * (z.square().mean(-1, keepdim=True) + 1e-12).rsqrt()
    result = z.new_empty((len(recipes), z.shape[-1]))
    size = (recipes >= 0).sum(1)
    for k in range(1, 7):
        rows = np.flatnonzero(size == k)
        if not len(rows):
            continue
        ix = torch.as_tensor(recipes[rows, :k], device=z.device, dtype=torch.long)
        dest = torch.as_tensor(rows, device=z.device)
        result[dest] = z[ix[:, 0]] if k == 1 else scaled[ix].mean(1)
    if not torch.isfinite(result).all() or (result.norm(dim=1) == 0).any():
        raise ValueError("Invalid candidate vectors")
    return result


def literal_top10(scores):
    """Tie-break literal IDs by smaller ID. Evaluation uses strict rank instead."""
    val, ids = scores.topk(11, dim=1)
    cutoff = val[:, 9:10]
    # Select all strictly better IDs, then the smallest needed IDs at the boundary.
    # An integer secondary key avoids sorting the entire vocabulary for BF16 ties.
    tied = val[:, 9] == val[:, 10]
    ix = ids[:, :10].clone()
    if tied.any():
        sub = scores[tied]
        threshold = cutoff[tied]
        cols = torch.arange(scores.size(1), device=scores.device, dtype=torch.int32)
        key = torch.where(
            sub > threshold,
            2 * scores.size(1) - cols,
            torch.where(sub == threshold, scores.size(1) - cols, -1),
        )
        ix[tied] = key.topk(10, dim=1).indices
    ix = ix.sort(1).values
    s = scores.gather(1, ix)
    order = s.argsort(dim=1, descending=True, stable=True)
    return ix.gather(1, order).int(), s.gather(1, order), tied


def decode(model, mask, x, labels):
    # The only label-dependent operation is scoring. Its output is never passed
    # to the proposal/selection functions. Avoid storing terabytes of dense logits.
    forms = [
        torch.tensor(v, device=x.device, dtype=torch.long) for v in labels.values()
    ]
    ids, values, ties, ranks, best_scores = [], [], [], [], []
    for part in x.split(CHUNK):
        logits = native_logits(model, part, mask)
        top, val, tied = literal_top10(logits)
        ids.append(top)
        values.append(val)
        ties.append(tied)
        best = torch.stack([logits.index_select(1, f).amax(1) for f in forms], 1)
        best_scores.append(best)
        ranks.append(
            torch.stack(
                [1 + (logits > b[:, None]).sum(1, dtype=torch.int32) for b in best.T], 1
            )
        )
        del logits
    out = {
        name: torch.cat(parts).cpu().numpy()
        for name, parts in (
            ("top10", ids),
            ("values", values),
            ("ties", ties),
            ("ranks", ranks),
            ("best_scores", best_scores),
        )
    }
    if (
        not np.isfinite(out["values"]).all()
        or not np.isfinite(out["best_scores"]).all()
    ):
        raise ValueError("Nonfinite top or target scores")
    return out


def select_all(x, pools, ids, seed):
    # Calculate unit vectors once. Gather local cosine submatrices in GPU batches.
    unit = F.normalize(x, dim=1)
    priority = np.random.default_rng(seed).permutation(len(x))
    orders = []
    for start in range(0, len(pools), 16):
        block = pools[start : start + 16]
        sites = torch.as_tensor(block.clip(min=0), device=x.device, dtype=torch.long)
        local = unit[sites]
        gram = torch.bmm(local, local.transpose(1, 2)).cpu().numpy()
        for pool, mat in zip(block, gram, strict=True):
            orders.append(selectors(pool, ids, mat, priority))
    return np.stack(orders)


def evaluate(orders, ranks):
    """Derive every cutoff from one nested ordering. Store the winning global ID."""
    from design import CAPS

    effective = (orders >= 0).sum(-1)
    safe = orders.clip(min=0)
    matrix = ranks[safe]
    matrix[orders < 0] = np.iinfo(np.int32).max
    winners, best = [], []
    for cap in CAPS:
        idx = matrix[:, :, :cap, :].argmin(2)
        winners.append(
            np.take_along_axis(safe[:, :, :, None], idx[:, :, None, :], 2).squeeze(2)
        )
        best.append(matrix[:, :, :cap, :].min(2))
    return (
        np.stack(best, 2),
        np.stack(winners, 2),
        np.minimum(effective[:, :, None], CAPS),
    )


@torch.inference_mode()
def main(shard):
    assert shard in (0, 1)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    cases = json.loads((HERE / "qwen.json").read_text())
    assert len(cases) == 329 and sum(len(r["labels"]) for r in cases) == 526
    signature = fingerprint()
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    print(
        "BOOT",
        signature,
        shard,
        socket.gethostname(),
        torch.cuda.get_device_name(),
        devices,
        flush=True,
    )
    assert torch.cuda.device_count() == 1
    SAVE.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    model, maps, mask = params()
    info = {
        "signature": signature,
        "shard": shard,
        "job": os.environ["SLURM_JOB_ID"],
        "host": socket.gethostname(),
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "rev": REV,
        "lens": LENS,
    }
    atomic_json(REPORT / f"hardware-{shard}.json", info)
    print("READY", maps.shape, model._lm_head.weight.shape, mask.numel(), flush=True)
    for count, i in enumerate(range(shard, len(cases), 2), 1):
        path = SAVE / f"{i:03d}.npz"
        if path.is_file():
            with np.load(path) as a:
                assert str(a["signature"]) == signature and int(a["index"]) == i
            continue
        case = cases[i]
        t = [perf_counter()]

        def tick(t=t):
            torch.cuda.synchronize()
            t.append(perf_counter())

        z = transport(i, case, maps)
        tick()
        names, recipes, family, pools = plan(i, len(case["ids"]))
        x = vectors(z, recipes)
        tick()
        decoded = decode(model, mask, x, case["labels"])
        tick()
        orders = select_all(x, pools, decoded["top10"], SEED + i)
        tick()
        best, winners, actual = evaluate(orders, decoded["ranks"])
        vanilla = decoded["ranks"][:7].min(0)
        assert np.all(best <= vanilla) and np.all(orders[:, :, :7] == np.arange(7))
        assert best.shape == (271, 3, 4, len(vanilla))
        tick()
        commit(
            path,
            signature=signature,
            index=i,
            job=info["job"],
            task=case["task"],
            item=case["item"],
            targets=list(case["labels"]),
            seed=SEED + i,
            names=np.asarray(names),
            recipes=recipes,
            family=family,
            pools=pools,
            orders=orders,
            actual=actual,
            best=best,
            winners=winners,
            vanilla=vanilla,
            transport=z.cpu().numpy(),
            seconds=np.diff(t),
            **decoded,
        )
        elapsed = perf_counter() - t[0]
        print(
            f"OK shard={shard} count={count}/{len(range(shard, 329, 2))} index={i} unique={len(x)} "
            f"pools={len(pools)} secs={elapsed:.2f} peak_GB={torch.cuda.max_memory_allocated() / 1e9:.2f}",
            flush=True,
        )
        del z, x, decoded
    atomic_json(REPORT / f"done-{shard}.json", info)
    print("SHARD FINISHED", shard, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))

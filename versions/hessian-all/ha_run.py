"""All-layer unprojected Hessian and previous-layer cross-token terms, written atomically."""

import argparse
import json
import os
import time
import signal
import subprocess
from pathlib import Path
import torch
from huggingface_hub.constants import HF_HUB_CACHE
from torch.nn.functional import cosine_similarity
from depth_common import ROOT, BANK
from ha_engine import PinnedBlocks, argument_map, function, jet, rules, token_pair

DATA = ROOT / "artifacts/hessian-all-v1"
OUT = ROOT / "results/hessian-all-v1"
OFFSETS = (1, 2, 4)
checkpoint_requested = False


def request_checkpoint(*unused):
    global checkpoint_requested
    checkpoint_requested = True


def requeue():
    job = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ['SLURM_ARRAY_TASK_ID']}"
    print("Requeuing from durable checkpoint", job, flush=True)
    subprocess.run(["scontrol", "requeue", job], check=True)
    raise SystemExit(0)


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True, mmap=True)


def write(value, p):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(f".{os.getpid()}.tmp")
    torch.save(value, tmp)
    tmp.replace(p)


def cohort(layer):
    keys = []
    labels = []
    positions = []
    vec = []
    for kind in ("fit", "eval"):
        count = 0
        for p in sorted(DATA.glob(kind + "-*.pt")):
            obj = load(p)
            vec.append(obj["h"][layer].float())
            keys.extend([(kind, *k) for k in obj["keys"]])
            labels.extend(obj["labels"])
            positions.extend(obj["positions"])
            count += len(obj["keys"])
        assert count == {"fit": 80, "eval": 329}[kind]
    assert len(keys) == len(set(k[1:] for k in keys)) == 409
    return torch.cat(vec), keys, labels, torch.tensor(positions)


def run_point(layer, index, mode, smoke=False):
    file = DATA / "corrections" / f"L{layer:02d}-N{index:02d}-{mode}.pt"
    if file.exists() and not smoke:
        return
    meta = json.loads((DATA / "metadata.json").read_text())
    doc, s = meta["points"][index]
    source = load(DATA / f"doc-{doc:02d}.pt")["h"]
    inputs, keys, _, positions = cohort(layer)
    mean = torch.cat(
        [load(p)[layer].float() for p in sorted(BANK.glob("wiki-*.pt"))[:8]]
    ).mean(0)
    directions = inputs - mean
    if smoke:
        directions = directions[:2]
        positions = positions[:2]
    n, _, d = directions.shape
    model = PinnedBlocks(
        Path(HF_HUB_CACHE) / "models--Qwen--Qwen3.6-27B/snapshots" / meta["revision"]
    )
    x = source[layer].unsqueeze(0).float().cuda()
    S = x.shape[1]
    args = argument_map(model.cfg, x)
    v = torch.zeros(n, S, d)
    a = torch.zeros_like(v)
    v[:, s] = directions[:, 0]
    pair1 = torch.zeros(n, 3, d)
    pair2 = torch.zeros_like(pair1)
    valid = torch.zeros(n, 3, dtype=torch.bool)
    mark = DATA / "progress" / f"L{layer:02d}-N{index:02d}-{mode}.pt"
    start = layer + 1
    if mark.exists() and not smoke:
        state = load(mark)
        x = state["x"].cuda()
        v = state["v"]
        a = state["a"]
        pair1, pair2, valid = state["first"], state["mixed"], state["valid"]
        start = state["next"]
    batch = 8
    for b in range(start, 64):
        block = model.block(b)
        f = function(block, args)
        tic = time.monotonic()
        with rules(block, mode):
            next_x = f(x)
            if b == layer + 1:
                similarity = float(
                    cosine_similarity(next_x[0], source[b].float().cuda()).min()
                )
                if similarity < 0.985:
                    raise ValueError(f"block replay mismatch {b} {similarity}")
            nv = torch.empty_like(v)
            na = torch.empty_like(a)
            i = 0
            while i < n:
                sl = slice(i, min(i + batch, n))
                xb = x.expand(sl.stop - i, -1, -1).contiguous()
                try:
                    _, dy, ddy = jet(f, xb, v[sl].cuda(), a[sl].cuda())
                    nv[sl] = dy.cpu()
                    na[sl] = ddy.cpu()
                    if b == layer + 1:
                        for k, lag in enumerate(OFFSETS):
                            if s - lag < 16:
                                continue
                            first, mixed = token_pair(
                                f,
                                xb,
                                directions[sl, 0].cuda(),
                                directions[sl, 1 + k].cuda(),
                                s,
                                lag,
                            )
                            valid[sl, k] = positions[sl] >= lag
                            pair1[sl, k] = first.cpu() * valid[sl, k, None]
                            pair2[sl, k] = mixed.cpu() * valid[sl, k, None]
                    i = sl.stop
                except torch.OutOfMemoryError:
                    if batch == 1:
                        raise
                    batch = max(1, batch // 2)
                    torch.cuda.empty_cache()
        if not torch.isfinite(na).all() or not torch.isfinite(nv).all():
            raise FloatingPointError(f"nonfinite layer {layer} block {b} {mode}")
        x = next_x
        v, a = nv, na
        del block, f
        if smoke:
            break
        if ((b - layer) % 8 == 0 or checkpoint_requested) and b < 63:
            write(
                dict(
                    x=x.cpu(),
                    v=v,
                    a=a,
                    first=pair1,
                    mixed=pair2,
                    valid=valid,
                    next=b + 1,
                ),
                mark,
            )
        if checkpoint_requested and b < 63:
            requeue()
        print(
            "source",
            layer,
            "cal",
            index,
            "mode",
            mode,
            "block",
            b,
            "secs",
            round(time.monotonic() - tic, 2),
            flush=True,
        )
    term = 0.5 * a[:, s : S - 1].sum(1)
    assert (
        torch.isfinite(term).all()
        and torch.isfinite(pair1).all()
        and torch.isfinite(pair2).all()
    )
    if smoke:
        assert term.norm() > 0 and pair1.norm() > 0 and pair2.norm() > 0
        return
    write(
        dict(
            layer=layer,
            index=index,
            mode=mode,
            point=(doc, s),
            keys=keys,
            self_h=term,
            first=pair1,
            mixed=pair2,
            valid=valid,
        ),
        file,
    )
    mark.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["preflight", "pilot", "extend"])
    parser.add_argument(
        "--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))
    )
    args = parser.parse_args()
    signal.signal(signal.SIGUSR1, request_checkpoint)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        if args.stage == "preflight":
            from ha_smoke import cfg

            for l in (0, 2, 62):
                for m in ("plain", "lrp"):
                    run_point(l, 0, m, True)
            print("27B preflight passed", flush=True)
        else:
            if args.stage == "pilot":
                tasks = [(0, args.index)]
            else:
                # Eight persistent shards fit within the cluster's 100 pending-job limit.
                tasks = [(q, l) for q in range(1, 16) for l in range(63)][
                    args.index :: 8
                ]
            for point, l in tasks:
                for m in ("plain", "lrp"):
                    run_point(l, point, m)
                    if checkpoint_requested:
                        requeue()

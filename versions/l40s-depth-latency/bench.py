"""Synchronous, paired one-token Qwen and OLMo timing. No model training."""

from contextlib import nullcontext
import hashlib
import json
import os
import random
import socket
import sys
import time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "live-kv-v1"))
from experiment import Run, staged_dispatch, sync, save, native_logits, literal_top10
from reader import Capture, sample, sites, vectors
from hlens.device import gpu_transfer

KIND = sys.argv[1]
N = {"qwen": 63, "olmo": 31}[KIND]
MODES = ("normal", "jpp7", f"jpp{N}", "prefix1000")
COUNTS = (0, 7, N, 1000)


# Measure paired synchronous overhead for seven and all intermediate layers and the KV
# reader.


def collect(capture, current, coords, length, device):
    # Keep the same staged transfer and FP32 transport as the seven-layer benchmark.
    values = {l: gpu_transfer(capture.states[l][-1:], device).float() for l in current}
    rows = {}
    for l in capture.sources:
        lag = np.unique(coords[coords[:, 1] == l, 2])
        # The current query is at length-1. Lag one must read length-2.
        positions = length - 1 - lag
        assert positions.min() >= 0 and positions.max() < length - 1
        pieces = gpu_transfer(capture.writes(l, positions, length), device).float()
        values[l] = torch.cat((values[l], pieces)) if l in values else pieces
        rows.update({(l, int(t)): int(l in current) + j for j, t in enumerate(lag)})
    return values, rows


def timed(run, ids, index, mode):
    # Qwen's cache is mutable. Prefill from scratch outside each measurement.
    cache = run.forward(ids[:, :-1]).past_key_values
    length = ids.size(1)
    sync()
    begin = time.perf_counter()
    if mode == "normal":
        out = run.forward(ids[:, -1:], cache)
    else:
        if mode == "prefix1000":
            # The original sampler deducts seven slots. We keep only pairs.
            anchors = []
            coords = sample(run.n, run.blocks, length, index, budget=1007)
        else:
            anchors = run.anchors if mode == "jpp7" else list(range(run.n))
            coords = np.empty((0, 3), dtype=int)
        current, layers = sites(anchors, coords)
        with Capture(run.model, current, layers).hooks() as live:
            out = run.forward(ids[:, -1:], cache)
    token = out.logits[0, -1].argmax()
    if mode != "normal":
        values, rows = collect(live, current, coords, length, run.device)
        x = vectors(values, rows, coords, anchors, run.maps)
        top = torch.cat(
            [
                literal_top10(native_logits(run.model, batch, run.mask))[0]
                for batch in x.split(192)
            ]
        )
    sync()
    elapsed = 1000 * (time.perf_counter() - begin)
    # Validate outside the latency window.
    result = dict(ms=elapsed, token=int(token), lists=0)
    if mode != "normal":
        assert tuple(top.shape) == (COUNTS[MODES.index(mode)], 10)
        assert torch.isfinite(x).all() and (x.norm(dim=1) > 0).all()
        result.update(
            lists=len(top),
            top_hash=hashlib.sha256(top.cpu().numpy().tobytes()).hexdigest(),
        )
        if mode == "prefix1000":
            assert len(coords) == 1000 and not anchors
        else:
            assert sorted(live.states) == anchors and not layers
            result["layers"] = anchors
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    hardware = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    assert len(hardware) == (2 if KIND == "qwen" else 1) and all(
        "L40S" in h for h in hardware
    )
    job = os.environ["SLURM_JOB_ID"]
    dest = ROOT / "results" / HERE.name / job / os.getenv("SLURM_RESTART_COUNT", "0")
    run = Run(KIND)
    assert run.n == N and run.anchors == [(N + 1) * k // 8 for k in range(1, 8)]
    cases = json.loads((HERE / f"{KIND}.json").read_text())
    assert len(cases) == 10
    with staged_dispatch() if KIND == "qwen" else nullcontext():
        ids = torch.tensor([cases[0]["ids"]], device=run.model.input_device)
        logits = run.forward(ids).logits.float()
        assert torch.isfinite(logits).all() and logits.std() > 1e-4
        for mode in MODES:
            timed(run, ids, cases[0]["index"], mode)
        print("WARMUP OK", hardware, flush=True)
        rng = random.Random(4109)
        rows = []
        for case in cases:
            i = case["index"]
            ids = torch.tensor([case["ids"]], device=run.model.input_device)
            assert (
                run.cases[i]["task"] == case["task"]
                and run.cases[i]["item"] == case["item"]
            )
            for repeat in range(3):
                order = list(MODES)
                rng.shuffle(order)
                trials = {mode: timed(run, ids, i, mode) for mode in order}
                assert len({z["token"] for z in trials.values()}) == 1
                rows.append(
                    dict(
                        index=i,
                        task=case["task"],
                        length=len(case["ids"]),
                        repeat=repeat,
                        order=order,
                        trials=trials,
                    )
                )
            print("FINISHED", i, len(rows), "of 30", flush=True)
            save(
                dest / "trials.json",
                dict(
                    job=job,
                    model=KIND,
                    gpus=hardware,
                    host=socket.gethostname(),
                    rows=rows,
                ),
            )
        for mode in MODES:
            times = np.array([row["trials"][mode]["ms"] for row in rows])
            if mode == "normal":
                base = times
            print(
                mode,
                "mean ms, median ms, mean added ms, overhead %",
                times.mean(),
                np.median(times),
                (times - base).mean(),
                100 * (times.mean() / base.mean() - 1),
            )
        print("COMPLETE", str(dest), flush=True)


if __name__ == "__main__":
    main()

"""Paired timing on saved seven-layer activations, one target per search."""

import json
import os
import socket
import sys
from time import perf_counter_ns

import numpy as np
import torch
from score import audit_scan, project, weights
from search import search_prefix
from settings import CAPTURE, COUNT, REV, ROOT, RUN, N, schedules

REPEATS = 4


# Compare full and early-stopped searches on identical prompts and confirm the identities
# of the winners.


def archived_winner(archive, col):
    """Reconstruct the reference using the order in the original candidate archive."""
    coords = archive["coords"]
    indices = archive["prefix_pairs"]
    singles = archive["single_ranks"][:, col]
    groups = np.arange(len(singles))[:, None]
    stages = [
        (groups, singles),
        (archive["pairs"][indices], archive["pair_ranks"][indices, col]),
    ]
    for size in range(3, 7):
        key = f"prefix_{col}_{size}"
        stages.append((archive[key + "_groups"], archive[key + "_ranks"]))
    groups, ranks = min((g for g in stages if g[1].size), key=lambda g: g[1].min())
    slot = int(ranks.argmin())
    return {"rank": int(ranks[slot]), "sites": coords[groups[slot]].tolist()}


def measure(blocks, layers, params, coords, forms, stop):
    head, gain, maps, mask = params
    torch.cuda.synchronize()
    start = perf_counter_ns()
    cache = project(blocks, layers, maps, head, gain, mask)
    torch.cuda.synchronize()
    ready = perf_counter_ns()
    result = search_prefix(cache, coords, forms, early_stop=stop)
    torch.cuda.synchronize()
    end = perf_counter_ns()
    timing = {"total_ms": (end - start) / 1e6, "search_ms": (end - ready) / 1e6}
    return result, timing


@torch.inference_mode()
def main(kind):
    torch.set_float32_matmul_precision("highest")
    job = os.environ["SLURM_JOB_ID"]
    dest = ROOT / "results/rank1-latency" / kind / job
    dest.mkdir(parents=True, exist_ok=True)
    params = weights(kind)
    layers = schedules(N[kind])["seven"]
    audit_scan()
    cases = json.loads((RUN / f"{kind}.json").read_text())
    assert len(cases) == COUNT[kind]
    hardware = {
        "gpu": torch.cuda.get_device_name(),
        "host": socket.gethostname(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "model": kind,
        "revision": REV[kind],
        "layers": layers,
        "repeats": REPEATS,
        "job": job,
    }
    (dest / "hardware.json").write_text(json.dumps(hardware))
    print(hardware, flush=True)
    serial = 0
    with (dest / "trials.jsonl").open("w", buffering=1) as output:
        for i, case in enumerate(cases):
            rec = torch.load(
                CAPTURE / kind / f"{i:03}.pt",
                weights_only=True,
                mmap=True,
                map_location="cpu",
            )
            assert rec["revision"] == REV[kind] and all(
                rec[k] == v for k, v in case.items()
            )
            assert rec["layers"] == list(range(N[kind]))
            blocks = torch.cat(
                [rec["past"][layers], rec["current"][layers, None]], dim=1
            )
            blocks = blocks.to("cuda", torch.float32)
            coords = [(p, layer) for p in range(rec["length"]) for layer in layers]
            archive_path = (
                CAPTURE / "candidates" / kind / "seven" / "jpp" / f"{i:03}.npz"
            )
            with np.load(archive_path, allow_pickle=False) as archive:
                meta = json.loads(archive["meta"].item())
                assert meta["ids"] == rec["ids"] and list(
                    meta["labels"].items()
                ) == list(rec["labels"].items())
                assert np.array_equal(archive["coords"], coords)
                refs = [archived_winner(archive, c) for c in range(len(rec["labels"]))]
            for col, (word, forms) in enumerate(rec["labels"].items()):
                if serial == 0:
                    for _ in range(3):
                        for stop in (False, True):
                            measure(blocks, layers, params, coords, forms, stop)
                winners = {}
                times = {"full": [], "early": []}
                for repeat in range(REPEATS):
                    order = (
                        ("early", "full")
                        if (repeat + serial) % 2
                        else ("full", "early")
                    )
                    for method in order:
                        result, timing = measure(
                            blocks, layers, params, coords, forms, method == "early"
                        )
                        assert result == winners.setdefault(method, result)
                        times[method].append(timing)
                for field in ("sites", "rank", "weights"):
                    assert winners["early"][field] == winners["full"][field], (
                        i,
                        word,
                        field,
                    )
                assert winners["early"]["candidates"] <= winners["full"]["candidates"]
                row = {
                    "index": i,
                    "task": case["task"],
                    "item": case["item"],
                    "target": word,
                    "archive": refs[col],
                    "winners": winners,
                    "timings": times,
                }
                print(json.dumps(row, allow_nan=False), file=output)
                serial += 1
            if (i + 1) % 50 == 0:
                print("completed", i + 1, "prompts,", serial, "targets", flush=True)
    print("finished", kind, len(cases), serial, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])

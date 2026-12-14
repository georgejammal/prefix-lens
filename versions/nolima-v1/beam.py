"""Replay the archived target-guided seven-layer beam on the same captured prefixes."""

from pathlib import Path
import sys, os, json, hashlib
import numpy as np
import torch
from search import search_prefix, Ranker
from score import weights, project, audit_scan
from settings import ROOT, STORAGE, N, schedules

HERE = Path(__file__).resolve().parent
# Explore long-context retrieval with NoLiMa. The sample, target words and metric differ
# from the five-task benchmark.


@torch.inference_mode()
def main(kind):
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    layers = schedules(N[kind])["seven"]
    cases = json.loads((HERE / "cases.json").read_text())
    out = ROOT / "results" / HERE.name / kind
    dest = out / "beam"
    dest.mkdir(exist_ok=True, parents=True)
    head, gain, maps, mask = weights(kind)
    maps = {i: maps[i] for i in layers}
    audit_scan()
    print("BEAM READY", kind, layers, torch.cuda.get_device_name(), flush=True)
    for i, c in enumerate(cases):
        # The main worker commits each bank before publishing its JSON record.
        # If the beam catches up, release the GPU. Resume the rest after main.
        source = out / "scores" / f"{i:03d}.json"
        if not source.exists():
            print("CAUGHT UP", kind, i, flush=True)
            return
        base = json.loads(source.read_text())
        target = dest / f"{i:03d}.json"
        if target.exists():
            assert json.loads(target.read_text())["sign"] == base["sign"]
            continue
        r = torch.load(
            STORAGE / HERE.name / kind / f"{i:03d}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        assert r["sign"] == base["sign"] and r["index"] == i and r["layers"] == layers
        blocks = r["blocks"].cuda().float()
        length = base["length"]
        assert blocks.shape == (7, length, head.shape[1])
        coords = [(t, l) for t in range(length) for l in layers]
        cache = project(blocks, layers, maps, head, gain, mask)
        assert cache.is_contiguous() and cache.size(0) == len(coords)
        rec = dict(index=i, sign=r["sign"], length=length)
        for col, key in enumerate(["target", "decoy"]):
            forms = c["forms"][kind][c[key]]
            single = Ranker(cache, {"target": forms}).ranks(
                [(j,) for j in range(len(coords))], [0]
            )[:, 0]
            result = search_prefix(cache, coords, forms, early_stop=True)
            assert 1 <= result["rank"] <= single.min()
            if i == 0:
                full = search_prefix(cache, coords, forms, early_stop=False)
                # Stopping at rank one changes the evaluation count only.
                assert all(result[k] == full[k] for k in ("rank", "sites", "weights"))
                assert result["candidates"] <= full["candidates"]
                print(
                    "EARLY STOP CHECK",
                    key,
                    result["candidates"],
                    full["candidates"],
                    flush=True,
                )
            result["single"] = int(single.min())
            result["current"] = int(single[-7:].min())
            rec[key] = result
        del cache, blocks
        tmp = target.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(target)
        print("BEAM", i, rec["target"]["rank"], rec["decoy"]["rank"], flush=True)
    print("COMPLETE", kind)


if __name__ == "__main__":
    main(sys.argv[1])

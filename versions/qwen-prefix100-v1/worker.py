"""Run four target-blind selectors on Qwen. Persist selections and Recall@10 evidence."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from search import (
    ANCHORS,
    BUDGETS,
    LAYERS,
    METHODS,
    READOUTS,
    candidate_bank,
    make_vectors,
    selections,
    site_scores,
)

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "qwen-sweep-v3"
sys.path.insert(0, str(PREVIOUS))
import run as previous
from jpp_eval import native_logits

OUT = previous.ROOT / "results" / HERE.name
NATIVE = previous.STORE / "route-search-v2/native/qwen/test"


def transported_states(index, case, maps):
    raw = torch.load(
        previous.SOURCE / f"{index:03d}.pt",
        weights_only=True,
        mmap=True,
        map_location="cpu",
    )
    assert raw["revision"] == previous.REV and raw["layers"] == list(range(LAYERS))
    assert all(raw[k] == case[k] for k in ("index", "item", "task", "ids"))
    x = torch.cat((raw["current"][:, None], raw["past"].flip(1)), dim=1).float().cuda()
    assert x.shape[:2] == (LAYERS, len(case["ids"]))
    return torch.bmm(x, maps.transpose(1, 2)).transpose(0, 1).contiguous().flatten(0, 1)


def attention(index, case):
    tab = torch.load(
        NATIVE / f"{index:03d}.pt", weights_only=True, mmap=True, map_location="cpu"
    )
    assert tab["ids"] == case["ids"] and tab["revision"] == previous.REV
    assert (
        len(tab["layers"]) == 16 and tab["graph"].shape[1:] == (len(case["ids"]),) * 2
    )
    assert torch.allclose(
        tab["graph"][:, -1].float(), tab["last"].float().mean(1), atol=0.005
    )
    return site_scores(tab["graph"].float().numpy(), tab["layers"])


def choose_all(index, token_count, z, site):
    seed = 20261211 + 100003 * index
    selected = {}
    for window, positions, sizes in (
        ("full", token_count, BUDGETS),
        ("last5", min(6, token_count), (10000,)),
    ):
        bank = candidate_bank(positions, seed)
        vectors = make_vectors(z, bank)
        picks = selections(vectors, bank, site, sizes, seed + 1601)
        for cap in sizes:
            for method in METHODS:
                ix = picks[method, cap]
                assert len(np.unique(ix)) == READOUTS and np.max(ix) < cap
                assert np.array_equal(ix[: len(ANCHORS)], np.arange(len(ANCHORS)))
                selected[f"{window}/{cap}/{method}"] = bank[ix]
        del vectors
    return selected


def grade_selected(model, mask, z, selected, labels):
    # Reuse identical selected recipes across the comparison. No unselected
    # candidate is ever evaluated by the vocabulary head.
    recipes = np.stack(list(selected.values()))
    union, back = np.unique(recipes.reshape(-1, 2), axis=0, return_inverse=True)
    back = back.reshape(recipes.shape[:2])
    readouts = make_vectors(z, union)
    top, hits = [], []
    forms = [torch.as_tensor(arr, device=z.device) for arr in labels.values()]
    for part in readouts.split(100):
        scores = native_logits(model, part, mask)
        ids, _, _ = previous.literal_top10(scores)
        # Official strict-greater rank <= 10 includes ties at the tenth boundary.
        cutoff = scores.topk(10, dim=1).values[:, -1]
        hit = torch.stack(
            [scores.index_select(1, f).amax(1) >= cutoff for f in forms], dim=1
        )
        hits.append(hit.cpu().numpy())
        top.append(ids.cpu().numpy())
    return dict(
        names=np.array(list(selected)),
        union=union,
        chosen=back.astype(np.int16),
        lists=np.concatenate(top),
        hits=np.concatenate(hits),
        targets=np.array(list(labels)),
    )


def fingerprint():
    paths = [HERE / n for n in ("search.py", "worker.py")]
    paths += [
        PREVIOUS / n
        for n in (
            "run.py",
            "jpp_eval.py",
            "qwen.json",
            "vocabulary-mask.json",
            "design.py",
        )
    ]
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


@torch.inference_mode()
def run(shard):
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    sig = fingerprint()
    cases = json.loads((PREVIOUS / "qwen.json").read_text())
    assert len(cases) == 329 and sum(len(c["labels"]) for c in cases) == 526
    print(
        "Loading frozen Qwen readout", shard, torch.cuda.get_device_name(), flush=True
    )
    decoder, maps, mask = previous.params()
    print("READY", sig, "shard", shard, flush=True)
    folder = OUT / "prompts"
    folder.mkdir(parents=True, exist_ok=True)
    for count, i in enumerate(range(shard, len(cases), 2), 1):
        path = folder / f"{i:03d}.npz"
        if path.exists():
            with np.load(path) as saved:
                assert str(saved["signature"]) == sig and int(saved["index"]) == i
            continue
        case = cases[i]
        z = transported_states(i, case, maps)
        site = attention(i, case)
        selected = choose_all(i, len(case["ids"]), z, site)
        data = grade_selected(decoder, mask, z, selected, case["labels"])
        previous.commit(
            path, index=i, item=case["item"], task=case["task"], signature=sig, **data
        )
        if count == 1 or count % 25 == 0:
            print(
                "CHECKPOINT",
                count,
                "shard",
                shard,
                "prompt",
                i,
                "settings",
                len(selected),
                "projections per setting",
                READOUTS,
                flush=True,
            )
    previous.atomic_json(
        OUT / f"done-{shard}.json",
        dict(shard=shard, signature=sig, job=os.environ["SLURM_JOB_ID"]),
    )
    print("COMPLETE", shard, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", type=int, choices=(0, 1))
    run(parser.parse_args().shard)

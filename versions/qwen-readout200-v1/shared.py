"""Common inference accounting: freeze 200 unique readouts, return their original lists."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen-prefix100-v1"))
from worker import previous, native_logits, transported_states
from search import ANCHORS, candidate_bank, candidate_scores, make_vectors, site_scores

N = 200
OUT = previous.ROOT / "results" / HERE.name
NAT = previous.STORE / "route-search-v2/native/qwen"
CASES = json.loads((previous.HERE / "qwen.json").read_text())


def setup():
    assert torch.cuda.device_count() == 1 and len(CASES) == 329
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    return previous.params()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def signature(script):
    return hashlib.sha256(
        (HERE / "shared.py").read_bytes() + Path(script).read_bytes()
    ).hexdigest()


def farthest(x, priority, first=7):
    """Exact incremental cosine selection with the same tie order as the 100-list study."""
    unit = F.normalize(x, dim=1)
    n = len(x)
    order = np.r_[np.arange(first), first + np.argsort(priority[first:])]
    order = torch.as_tensor(order, device=x.device)
    unit = unit.index_select(0, order)
    close = (unit @ unit[:first].T).amax(1)
    close[:first] = torch.inf
    picked = [order[:first]]
    for _ in range(N - first):
        ix = close.argmin().view(1)
        picked.append(order.index_select(0, ix))
        close = torch.maximum(
            close, torch.mv(unit, unit.index_select(0, ix).squeeze(0))
        )
        close.index_fill_(0, ix, torch.inf)
    return torch.cat(picked).cpu().numpy()


def grade(model, mask, x, labels):
    """Only called on the union of rows already selected by one or more methods."""
    forms = [torch.as_tensor(v, device=x.device) for v in labels.values()]
    lists = []
    hits = []
    for part in x.split(100):
        s = native_logits(model, part, mask)
        ids, values, _ = previous.literal_top10(s)
        cut = values[:, -1]
        best = torch.stack([s.index_select(1, k).amax(1) for k in forms], 1)
        assert torch.isfinite(best).all() and torch.isfinite(cut).all()
        lists.append(ids.cpu().numpy())
        hits.append((best >= cut[:, None]).cpu().numpy())
    return np.concatenate(lists), np.concatenate(hits)


def save_set(path, case, records, sig, **extra):
    # Store all returned lists, individual hits and recoverable provenance.
    for keys, ids, hits in records.values():
        assert (
            len(np.unique(keys, axis=0)) == N
            and ids.shape == (N, 10)
            and hits.shape == (N, len(case["labels"]))
        )
    previous.commit(
        path,
        names=np.array(list(records)),
        lists=np.stack([v[1] for v in records.values()]),
        hits=np.stack([v[2] for v in records.values()]),
        targets=np.array(list(case["labels"])),
        index=case["index"],
        task=case["task"],
        item=case["item"],
        signature=sig,
        **{"keys_" + str(i): v[0] for i, v in enumerate(records.values())},
        **extra,
    )


def exists(path, sig):
    if not path.is_file():
        return False
    with np.load(path) as z:
        assert str(z["signature"]) == sig
    return True

"""Intervene at all positions from the first identified token at each layer, inclusively."""

import hashlib
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch
import torch

HERE = Path(__file__).resolve().parent
GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
# Pin the original runners, including their batch sizes, controls and lag convention.
HASHES = {
    "allhits": (
        "1f080c8ad75898c393de4de892bce2533a9a5656d4a2a0d9f777713403f82c7e",
        "f20c84764b0d027c26fd4dd85a7249090f995616510fcf91e3460692e6e82838",
    ),
    "producer": (
        "c8568931cd647a20a7175706a61a02b40b929295adbd84ff23eca890fd0967dc",
        "416e41b5ece93c0e89929b662ad33e7b505aa02c35796b6d5e07793ae19eb797",
    ),
}


# Extend edits from each recovered earlier site to later positions within the layer.


def load(tag, kind):
    filename = HERE.parent / f"kv-{tag}-v1" / (kind + ".py")
    assert (
        hashlib.sha256(filename.read_bytes()).hexdigest()
        == HASHES[tag][kind == "evaluate"]
    )
    spec = importlib.util.spec_from_file_location(tag + "_" + kind, filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load("allhits", "plans")
producer = load("producer", "plans")
FROZEN = base.FROZEN
# (earlier block, current block, attention queries, minimum token position)
# The current block can either stay at t or start at the p of each successful pair.
SITES = {
    "producer_suffix": ("pre", None, False, 0),
    "output_suffix": ("post", None, False, 0),
    "current_suffix": (None, "suffix", False, 0),
    "producer_suffix_current_last": ("pre", "last", False, 0),
    "output_suffix_current_last": ("post", "last", False, 0),
    "producer_current_suffix": ("pre", "suffix", False, 0),
    "output_current_suffix": ("post", "suffix", False, 0),
    "producer_joint_suffix": ("pre", "suffix", True, 0),
    "output_joint_suffix": ("post", "suffix", True, 0),
    "producer_joint_suffix_current_last": ("pre", "last", True, 0),
    "output_joint_suffix_current_last": ("post", "last", True, 0),
    "current_attention_suffix": (None, "suffix", True, 0),
    "producer_current_suffix_skip0": ("pre", "suffix", False, 1),
    "output_current_suffix_skip0": ("post", "suffix", False, 1),
    "producer_suffix_skip0": ("pre", None, False, 1),
    "output_suffix_skip0": ("post", None, False, 1),
}
ROWS = ["clean", "vanilla", *SITES]
NATIVE = ROWS
assert len(ROWS) == len(base.ROWS) == len(producer.ROWS) == 18


def select(d):
    plan = base.select(d)
    t = len(d["tokens"]) - 1
    # Do not form a Cartesian product between current layers and earlier positions.
    pairs = [d["selected"]["pair_coords"][k] for k in plan["hits"]]
    starts = {}
    for i, j, lag in pairs:
        starts[i] = min(starts.get(i, t), t - lag)
    plan["current_starts"] = sorted(starts.items())
    plan["producer_sites"] = sorted((j - 1, p) for j, p in plan["edges"])
    assert sorted(starts) == plan["current"]
    return plan


def masks(plan, T):
    H = torch.zeros(63, len(ROWS), T, dtype=torch.bool)
    E = torch.zeros(63, len(ROWS), T, T, dtype=torch.bool)
    H[8:63:8, 1, 1:] = True
    for r, (early, current, attend, floor) in enumerate(SITES.values(), 2):
        if current:
            for i, p in plan["current_starts"]:
                H[i, r, T - 1 if current == "last" else max(floor, p) :] = True
        for j, p in plan["edges"]:
            if early:
                l = j - 1 if early == "pre" else j
                H[l, r, max(floor, p) :] = True
            if attend:
                E[j, r, p:, p] = True
    assert not H[:, 0].any() and not E.triu(1).any()
    return H, E


def runners():
    # Isolated imports let the producer forward pass consume the new suffix masks.
    bundles = []
    for tag, defs, grid in [
        ("suffix", sys.modules[__name__], GRID),
        ("allhits", base, (3.0,)),
        ("producer", producer, (3.0,)),
    ]:
        with patch.dict(sys.modules, {"plans": defs}):
            runner = load("producer" if tag == "suffix" else tag, "evaluate")
        runner.GRID = grid
        assert runner.ROWS == defs.ROWS and runner.masks is defs.masks
        bundles.append((tag, runner))
    return bundles

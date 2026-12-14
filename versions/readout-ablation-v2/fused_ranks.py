"""Exact FP32 vocabulary scan with no materialized mixture-by-vocabulary tensor."""

import os
from settings import ROOT

# Compute nodes do not mount the login home at its canonical path.
os.environ.setdefault(
    "TRITON_CACHE_DIR", str(ROOT / "readout-ablation-v2" / "triton-cache")
)

import torch
import triton
import triton.language as tl


@triton.jit
def _scan(
    cache,
    indices,
    best,
    tie_id,
    partial,
    vocab: tl.constexpr,
    arity: tl.constexpr,
    tiles: tl.constexpr,
    block: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    ids = tile * block + tl.arange(0, block)
    source = tl.load(indices + row * arity)
    value = tl.load(cache + source.to(tl.int64) * vocab + ids, ids < vocab, other=0.0)
    for j in tl.static_range(1, arity):
        source = tl.load(indices + row * arity + j)
        value += tl.load(
            cache + source.to(tl.int64) * vocab + ids, ids < vocab, other=0.0
        )
    threshold = tl.load(best + row)
    token = tl.load(tie_id + row)
    ahead = (value > threshold) | ((value == threshold) & (ids < token))
    tl.store(
        partial + row * tiles + tile,
        tl.sum((ahead & (ids < vocab)).to(tl.int32), axis=0),
    )


def scan(cache, groups, forms):
    assert cache.is_contiguous() and cache.dtype == torch.float32
    ids = torch.as_tensor(groups, device=cache.device, dtype=torch.int32)
    # The accepted forms are sorted. max returns the lowest-ID winner on a tie.
    small = cache[ids[:, 0, None], forms]
    for j in range(1, ids.size(1)):
        small.add_(cache[ids[:, j, None], forms])
    best, slot = small.max(1)
    block = 512
    tiles = triton.cdiv(cache.size(1), block)
    partial = torch.empty((len(groups), tiles), device=cache.device, dtype=torch.int32)
    _scan[(len(groups), tiles)](
        cache,
        ids,
        best,
        forms[slot],
        partial,
        cache.size(1),
        ids.size(1),
        tiles,
        block,
        enable_fp_fusion=False,
    )
    return 1 + partial.sum(1, dtype=torch.int32)

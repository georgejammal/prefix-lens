"""Extract earlier-token head contributions and their marginal MLP responses at the designated query."""

from contextlib import ExitStack
from functools import partial
import hashlib
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


# Compare fixed heads with activation-conditioned routing. Replay the same selected heads
# with and without a marginal MLP response.


def signature(*files):
    d = hashlib.sha256()
    for k in files:
        d.update(Path(k).read_bytes())
    return d.hexdigest()


def rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-12).rsqrt()


def extract(m, ids, L):
    """No LM head call. Input is a single unpadded causal prefix."""
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    store = {}

    def observe(mod, q, k, v, *args, **kw):
        j = mod.layer_idx
        if j < L:
            assert q.shape == k.shape == v.shape and q.shape[2] == ids.shape[1]
            assert not mod.sliding_window or mod.sliding_window >= ids.size(1)
            store[j, "qkv"] = (q[0, :, -1:], k[0], v[0])
        return sdpa(mod, q, k, v, *args, **kw)

    def record(i, which, mod, inp, out):
        store[i, which] = out[0, -1]
        if which == "att":
            store[i, "raw"] = inp[0][0, -1]
        if which == "state":
            store[i, "input"] = inp[0][0, -1]

    with ExitStack() as stack:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = observe
        stack.callback(ALL_ATTENTION_FUNCTIONS.__setitem__, "sdpa", sdpa)
        for i, b in enumerate(m.layers[:L]):
            for which, sub in [
                ("att", b.post_attention_layernorm),
                ("state", b),
                ("ff", b.post_feedforward_layernorm),
            ]:
                stack.callback(
                    sub.register_forward_hook(partial(record, i, which)).remove
                )
        m.forward(ids)
    features = []
    for j, b in enumerate(m.layers[:L]):
        q, k, v = store[j, "qkv"]
        H, _, D = q.shape
        a = b.self_attn
        p = ((q.float() @ k.float().transpose(-2, -1)) * a.scaling).softmax(-1)
        all_values = (p @ v.float()).squeeze(1)
        # Do not softmax again after dropping the current term. The prefix must
        # retain exactly the mass assigned by the model, including the BOS position.
        past_values = (p[:, :, :-1] @ v[:, :-1].float()).squeeze(1)
        # Each head uses its own columns of W_o but shares the actual full-attention normalizer.
        norm = b.post_attention_layernorm
        scale = (
            norm.weight.float()
            * (store[j, "raw"].float().square().mean() + norm.variance_epsilon).rsqrt()
        )
        assert a.o_proj.bias is None
        pieces = (
            torch.einsum(
                "xhd,ohd->xho",
                torch.stack([all_values, past_values]).to(v.dtype),
                a.o_proj.weight.view(-1, H, D),
            ).float()
            * scale
        )
        full, c = pieces.unbind()
        mid = store[j, "input"] + store[j, "att"]
        # Hold every other write constant. Use the same batched MLP kernel for both terms.
        cf = torch.cat((mid[None, :], (mid.float() - c).to(mid.dtype)))
        ff = b.post_feedforward_layernorm(b.mlp(cf)).float()
        delta = ff[0] - ff[1:]
        check = torch.stack(
            [
                F.cosine_similarity(full.sum(0), store[j, "att"].float(), dim=0),
                F.cosine_similarity(ff[0], store[j, "ff"].float(), dim=0),
            ]
        )
        # A control for choosing large contributions that focus on earlier non-initial positions.
        attention_strength = c.norm(dim=-1) * p[:, 0, 1:-1].norm(dim=-1)
        features.append(
            (store[j, "state"].float(), c, delta, check, attention_strength)
        )
    h, c, d, checks, strength = [torch.stack(group) for group in zip(*features)]
    assert checks.min() > 0.98 and torch.isfinite(d).all(), checks.amin(0)
    return h, c, d, checks.amin(0), strength


def representations(h, c, d, M):
    # All transformations until the shared native norm/head operate in residual space.
    both = {}
    for tag, u, v, w in [
        ("native", h, c, d),
        (
            "mapped",
            (h[:, None] @ M.transpose(1, 2)).squeeze(1),
            c @ M.transpose(1, 2),
            d @ M.transpose(1, 2),
        ),
    ]:
        both[tag + "_state"] = u
        both[tag + "_pair"] = torch.stack([v, w], 2)
        both[tag + "_mix"] = 0.5 * (rms(u)[:, None] + rms(v + w))
    return both

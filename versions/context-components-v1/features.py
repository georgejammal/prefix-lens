"""A single unpadded prefix pass. No vocabulary or target is used for extraction."""

from contextlib import ExitStack
from functools import partial
import torch
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def unit(x):
    return F.normalize(x.float(), dim=-1, eps=1e-9)


def factor(norm, raw):
    # All addends must share the divisor of the native full output.
    eps = norm.variance_epsilon if hasattr(norm, "variance_epsilon") else norm.eps
    gain = norm.weight.float() + (1 if hasattr(norm, "eps") else 0)
    return gain * (raw.float().square().mean() + eps).rsqrt()


def topmask(scores, k):
    return torch.zeros_like(scores).scatter_(-1, scores.topk(k).indices, 1)


def measures(block, inp, out, qkv, raw_a, raw_m, up, gated):
    """Per-head, per-source, and per-neuron additive decompositions in residual space."""
    att = block.self_attn
    q, k, v = qkv
    length = k.shape[1]
    assert (
        length == out.shape[0]
        and length > 2
        and not getattr(att, "attn_logit_softcapping", None)
    )
    assert not getattr(att, "sliding_window", None) or length <= att.sliding_window
    groups = att.num_key_value_groups
    score = (q.reshape(k.size(0), groups, -1) @ k.transpose(1, 2)) * att.scaling
    prob = score.view(q.size(0), length).float().softmax(-1)
    v = v.repeat_interleave(groups, dim=0)
    weighted = (v * prob.to(v.dtype).unsqueeze(-1)).transpose(0, 1)
    head = weighted.float().sum(0)
    H, D = head.shape
    h = inp[-1]
    a = block.post_attention_layernorm(raw_a)
    m = block.post_feedforward_layernorm(raw_m)
    fa = factor(block.post_attention_layernorm, raw_a)
    fm = factor(block.post_feedforward_layernorm, raw_m)
    heads = (
        torch.einsum(
            "hd,ohd->ho", head.to(v.dtype), att.o_proj.weight.view(-1, H, D)
        ).float()
        * fa
    )
    writes = att.o_proj(weighted.flatten(1)).float() * fa
    # The attention peak without the prefix sink; the first token remains in native attention.
    past = writes[:-1]
    mass = prob[:, :-1].mean(0)
    energy = past.norm(dim=-1)
    novelty = (unit(past) * unit(m)).sum(-1)

    def choose(rank):
        return past.index_select(
            0,
            rank.masked_fill(torch.arange(length - 1, device=h.device) == 0, -torch.inf)
            .argmax()
            .view(1),
        )[0]

    pick = choose(energy)
    aligned = choose(novelty)
    # Distinguish heads retrieving specific sources from diffuse or redundant heads.
    focus = (prob * prob.clamp_min(1e-20).log()).sum(-1)
    hn = heads.norm(dim=-1)
    agree = unit(heads) @ unit(m)
    signal = (prob[:, 1:-1] ** 2).sum(1).sqrt() * hn
    scoreheads = torch.stack((focus, hn, agree, signal, -agree))
    hm = torch.cat([topmask(scoreheads, 1), topmask(scoreheads, max(2, H // 4))])
    groups_h = hm @ heads
    # Center value reads on the current query's departure from uniform attention.
    contrast = prob[:, :-1] - prob[:, :-1].mean(-1, keepdim=True)
    sub = torch.stack((contrast, contrast.relu(), (-contrast).relu()))
    contrast_w = (
        att.o_proj(
            torch.einsum("rht,htd->rhd", sub, v[:, :-1].float()).flatten(1).to(v.dtype)
        ).float()
        * fa
    )
    # MLP: disjoint pre-down channels, gate/up disagreement and position novelty.
    act = gated[-1].float()
    u = up[-1].float()
    delta = act - gated[:-1].float().mean(0)
    ranks = torch.stack([act.abs(), delta.abs(), u.abs(), act, -act])
    masks = torch.cat([topmask(ranks, 8), topmask(ranks, 128)])
    pieces = (
        block.mlp.down_proj(
            torch.cat((masks * act, delta[None], u[None])).to(v.dtype)
        ).float()
        * fm
    )
    # Isolate the MLP change induced by attention, holding the incoming residual fixed.
    mid = h + a
    cf = torch.stack([h, mid, mid - pick.to(h.dtype), mid - aligned.to(h.dtype)])
    if hasattr(block, "pre_feedforward_layernorm"):
        cf = block.pre_feedforward_layernorm(cf)
    reaction = block.post_feedforward_layernorm(block.mlp(cf)).float()
    # Local n-grams: strongest contiguous mass and its change relative to the background.
    spanmass = mass[1:]
    winsize = min(3, len(spanmass))
    span = spanmass.unfold(0, winsize, 1).sum(1).argmax()
    idx = span + 1 + torch.arange(winsize, device=h.device)
    gram = past.index_select(0, idx).sum(0)
    prev = out[:-1].float()
    recall = (mass[1:] / mass[1:].sum().clamp_min(1e-20)) @ prev[1:]
    # A causal, decaying prefix memory and the attention-weighted association with its successor.
    weights = mass[1:].clamp_min(1e-12)
    prob_ctx = weights / weights.sum()
    gate = (weights / (weights + weights.mean())).clamp(0.02, 0.98)
    retention = (1 - gate).flip(0).cumprod(0).flip(0)
    rec = (gate * torch.cat((retention[1:], gate.new_ones(1)))) @ prev[1:]
    successor = prob_ctx @ out[2:].float()
    data = {
        "state": out[-1],
        "att": a,
        "ff": m,
        "update": out[-1] - h,
        "self": writes[-1],
        "past": past.sum(0),
        "content": past[1:].sum(0),
        "peak": pick,
        "aligned": aligned,
        "anti": choose(-novelty),
        "span": gram,
        "respool": recall,
        "memory": rec,
        "successor": successor,
        "catch": reaction[1] - reaction[0],
        "effect": reaction[1] - reaction[2],
        "response": reaction[1] - reaction[3],
        "uniform_diff": contrast_w[0],
        "excess": contrast_w[1],
        "deficit": contrast_w[2],
    }
    data.update(
        dict(
            zip(
                [
                    "focus",
                    "strong",
                    "support",
                    "specific",
                    "oppose",
                    "focusQ",
                    "strongQ",
                    "supportQ",
                    "specificQ",
                    "opposeQ",
                ],
                groups_h,
            )
        )
    )
    data.update(
        dict(
            zip(
                [
                    "active8",
                    "novel8",
                    "up8",
                    "pos8",
                    "neg8",
                    "active128",
                    "novel128",
                    "up128",
                    "pos128",
                    "neg128",
                    "novel",
                    "up",
                ],
                pieces,
            )
        )
    )
    audit = torch.stack(
        [
            F.cosine_similarity(a[None].float(), x.sum(0, keepdim=True)).squeeze()
            for x in (heads, writes)
        ]
    )
    return data, audit


@torch.no_grad()
def extract(model, ids, n):
    captured = {}

    def hook(j, tag, module, inputs, output):
        captured[j, tag] = output[0]
        if tag == "out":
            captured[j, "in"] = inputs[0][0]
        if tag == "ff":
            captured[j, "gated"] = inputs[0][0]

    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def observe(module, query, key, value, *args, **kw):
        captured[module.layer_idx, "qkv"] = (query[0, :, -1:], key[0], value[0])
        return sdpa(module, query, key, value, *args, **kw)

    with ExitStack() as stack:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = observe
        stack.callback(ALL_ATTENTION_FUNCTIONS.__setitem__, "sdpa", sdpa)
        for j in range(n):
            b = model.layers[j]
            for tag, module in [
                ("out", b),
                ("att", b.self_attn.o_proj),
                ("ff", b.mlp.down_proj),
                ("up", b.mlp.up_proj),
            ]:
                stack.callback(
                    module.register_forward_hook(partial(hook, j, tag)).remove
                )
        model.forward(ids)
    data = []
    checks = []
    for j in range(n):
        b = model.layers[j]
        row, ck = measures(
            b,
            captured[j, "in"],
            captured[j, "out"],
            captured[j, "qkv"],
            captured[j, "att"][-1],
            captured[j, "ff"][-1],
            captured[j, "up"],
            captured[j, "gated"],
        )
        data.append(torch.stack([x.to(torch.bfloat16) for x in row.values()]))
        checks.append(ck)
    scores = torch.stack(checks)
    data = torch.stack(data)
    assert torch.isfinite(data).all() and scores.min() > 0.97, scores
    return list(row), data, scores.amin(0).cpu().tolist()

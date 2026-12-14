"""Counterfactual last-token decoding under controlled exchanges of internal tensors."""

import torch
from torch.nn import functional as F
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb


def flags(*names):
    return {k: True for k in names}


def specs(x, case):
    """The only query manipulated is the final query. K and V exclude the final token."""
    L, H, T, D = x["k"].shape
    p = torch.arange(T - 1)
    cue = (p >= case["start"]) & (p < case["stop"])
    names = {
        "clean": {},
        "all": flags("k", "v"),
        "q": flags("q"),
        "k": flags("k"),
        "v": flags("v"),
        "qk": flags("q", "k"),
        "qv": flags("q", "v"),
        "qkv": flags("q", "k", "v"),
        "weights_only": flags("weights"),
        "values_fixed_map": flags("original_map", "v"),
        "all_fixed_map": flags("weights", "v"),
        "fixed_query": flags("baseline_query", "k", "v"),
    }
    for key, mask in [
        ("cue", cue),
        ("suffix", p >= case["stop"]),
        ("before", p < case["start"]),
    ]:
        for mode in ["k", "v", "kv"]:
            names[key + "_" + mode] = dict(pos=mask, **flags(*mode))
    for i in range(T - 1):
        names[f"pos_{i}"] = dict(pos=p == i, **flags("k", "v"))
    for j in range(L):
        at = torch.arange(L) == j
        for label, inc in [
            ("layer", at),
            ("omit", ~at),
            ("through", torch.arange(L) <= j),
            ("from", torch.arange(L) >= j),
        ]:
            names[f"{label}_{j}"] = dict(
                route=inc[:, None].expand(-1, H), **flags("k", "v")
            )
    return names


def masks(x, specs):
    L, H, T, D = x["k"].shape
    n = len(specs)
    out = torch.zeros(n, 7, L, H, T - 1, dtype=torch.bool)
    for i, s in enumerate(specs):
        route = s.get("route", torch.ones(L, H, dtype=torch.bool))
        pos = s.get("pos", torch.ones(T - 1, dtype=torch.bool))
        for j, key in enumerate(
            ("k", "v", "q", "baseline_query", "weights", "original_map", "mlp")
        ):
            if key == "mlp":
                if "mlp" in s:
                    out[i, j] = s["mlp"][:, None, None]
            elif s.get(key):
                out[i, j] = route[:, :, None] & pos
    return out.permute(2, 1, 0, 3, 4).contiguous().to(x["k"].device)


def replay(m, x, y, ms, keep_layers=False):
    """Recompute all final-token layers. The autoregressive mask prevents feedback into earlier tokens."""
    B = ms.shape[2]
    L, H, T, D = x["k"].shape
    assert y["k"].shape == x["k"].shape and torch.equal(
        x["input"][0, -1], y["input"][0, -1]
    )
    hidden = x["input"][0, -1:].expand(B, -1).contiguous()
    device = hidden.device
    cfg = m._text_module.config
    rope = {
        s: m._text_module.rotary_emb(hidden, torch.tensor([[T - 1]], device=device), s)
        for s in set(cfg.layer_types)
    }
    trajectory = []
    for j, b in enumerate(m.layers):
        a = b.self_attn
        assert not a.sliding_window or T <= a.sliding_window
        q = a.q_norm(a.q_proj(hidden)).view(B, H, 1, D)
        k = a.k_norm(a.k_proj(hidden)).view(B, H, 1, D)
        v = a.v_proj(hidden).view(B, H, 1, D)
        q, k = apply_rotary_pos_emb(q, k, *rope[a.attention_type])
        key, val, query, clean_query, weights, orig, lock = ms[j]

        def splice(field, mask, current):
            before = torch.where(
                mask[..., None], y[field][j, :, :-1], x[field][j, :, :-1]
            )
            return torch.cat((before, current), 2)

        K = splice("k", key, k)
        V = splice("v", val, v)
        q = torch.where(query[:, :, :1, None], y["q"][j, :, -1:], q)
        q = torch.where(clean_query[:, :, :1, None], x["q"][j, :, -1:], q)
        att = F.scaled_dot_product_attention(q, K, V, scale=a.scaling)
        fixed_prob = torch.where(
            weights[:, :, :1], y["prob"][j, :, -1], x["prob"][j, :, -1]
        )
        fixed = (fixed_prob[:, :, None, :] @ V.float()).to(hidden.dtype)
        att = torch.where((weights | orig)[:, :, :1, None], fixed, att)
        mid = hidden + b.post_attention_layernorm(a.o_proj(att.reshape(B, H * D)))
        ff = b.post_feedforward_layernorm(b.mlp(mid))
        hidden = mid + torch.where(lock[:, 0, :1], x["mlp"][j, -1], ff)
        if keep_layers:
            trajectory.append(hidden)
    return torch.stack(trajectory) if keep_layers else hidden


def native(m, x, y, scheme):
    """Single-run check against the unchanged full HF forward with SDPA hooks on the last row only."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    ms = masks(x, [scheme])

    def override(mod, q, k, v, *args, **kw):
        normal, aux = sdpa(mod, q, k, v, *args, **kw)
        j = mod.layer_idx
        key, val, query, baseq, weights, orig, _ = ms[j]

        def splice(field, mask, current):
            before = torch.where(
                mask[..., None], y[field][j, :, :-1], current[:, :, :-1]
            )
            return torch.cat([before, current[:, :, -1:]], 2)

        K = splice("k", key, k)
        V = splice("v", val, v)
        q = torch.where(query[:, :, :1, None], y["q"][j, :, -1:], q[:, :, -1:])
        q = torch.where(baseq[:, :, :1, None], x["q"][j, :, -1:], q)
        row = F.scaled_dot_product_attention(q, K, V, scale=mod.scaling)
        result = normal.clone()
        result[:, -1] = row.squeeze(2)
        return result, aux

    try:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = override
        hidden = m.forward(x["ids"][None, :]).last_hidden_state
        return m._lm_head(hidden[0, -1]).float()
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa

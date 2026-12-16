"""Prefix Lens. Reuse one fixed head order per model for every prompt."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import copy
from functools import partial

import torch
from torch import nn
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


def rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-12).rsqrt()


def transfer(x, device):
    """Use host staging for the two-card Qwen setup."""
    dest = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    if x.is_cuda and dest.type == "cuda" and x.device != dest:
        return x.cpu().to(dest)
    return x.to(dest)


class PrefixInteraction(nn.Module):
    """One shared rank-96 interaction. The last dimension is the residual width."""

    def __init__(self, width):
        super().__init__()
        self.left = nn.Linear(width, 96, bias=False)
        self.right = nn.Linear(width, 96, bias=False)
        self.out = nn.Linear(96, width, bias=False)
        # A new fit starts at the equal-weight mean. Loading a fit replaces U.
        nn.init.zeros_(self.out.weight)

    def forward(self, h, c):
        # h and c already share a layer map and have been normalized separately.
        return 0.5 * (h + c) + self.out(self.left(h) * self.right(c))


@contextmanager
def capture(model, layers):
    """Read the last query after RoPE and cache update without changing SDPA."""
    states, qkv, gates, raw = {}, {}, {}, {}

    def save_state(j, module, inputs, output):
        x = output[0] if isinstance(output, tuple) else output
        states[j] = x[0, -1]

    def save_gate(j, dim, module, inputs, output):
        # Qwen packs each query head next to its own gate channels.
        gates[j] = output[0, -1].view(-1, 2 * dim)[:, dim:].sigmoid()

    def save_raw(j, module, inputs, output):
        raw[j] = output[0, -1]

    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def observe(module, query, key, value, *args, **kwargs):
        qkv[module.layer_idx] = query[0, :, -1:], key[0], value[0]
        return sdpa(module, query, key, value, *args, **kwargs)

    # Attention configs can be shared. Give only the selected modules a
    # private observer and restore every config and hook even on exceptions.
    with ExitStack() as stack:
        name = f"prefix_lens_{id(observe)}"
        ALL_ATTENTION_FUNCTIONS[name] = observe
        stack.callback(ALL_ATTENTION_FUNCTIONS.__delitem__, name)
        for j in layers:
            block = model.layers[j]
            attn = block.self_attn
            if attn.config._attn_implementation != "sdpa":
                raise ValueError("Prefix Lens requires SDPA")
            stack.callback(setattr, attn, "config", attn.config)
            attn.config = copy(attn.config)
            attn.config._attn_implementation = name
            stack.callback(block.register_forward_hook(partial(save_state, j)).remove)
            stack.callback(
                attn.o_proj.register_forward_hook(partial(save_raw, j)).remove
            )
            if attn.q_proj.out_features != attn.o_proj.in_features:
                hook = attn.q_proj.register_forward_hook(
                    partial(save_gate, j, attn.head_dim)
                )
                stack.callback(hook.remove)
        yield states, qkv, gates, raw


def decompose(block, qkv, raw, gate, length):
    """Return earlier writes and individual per-position contributions to each head.
    Sum all tokens, including self, to verify agreement with the native attention output.
    """
    q, k, v = qkv
    a = block.self_attn
    window = getattr(a, "sliding_window", None)
    if k.shape[1] != length or v.shape[1] != length or (window and length > window):
        raise ValueError("Pass an unpadded prefix that fits the attention window")
    H, _, D = q.shape
    k, v = [x.repeat_interleave(a.num_key_value_groups, 0) for x in [k, v]]
    if k.shape != v.shape or k.shape != (H, length, D):
        raise ValueError("Unexpected grouped attention layout")
    # Normalize over the full context, including the current key.
    att = (q.float() @ k.float().transpose(-2, -1) * a.scaling).softmax(-1)
    val = v.float()
    if gate is not None:
        val = val * gate[:, None].float()
    # Slice the head axis of W_o. Only the second sum omits the current value.
    W = a.o_proj.weight.view(-1, H, D)
    full, past = torch.einsum(
        "bhd,nhd->bhn",
        torch.cat((att @ val, att[:, :, :-1] @ val[:, :-1]), 1)
        .transpose(0, 1)
        .to(W.dtype),
        W,
    ).float()
    cosine = torch.nn.functional.cosine_similarity(full.sum(0), raw.float(), dim=0)
    factor = None
    if gate is None:
        # OLMo and Gemma normalize the sum, so reuse its observed RMS divisor.
        norm = block.post_attention_layernorm
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
        if eps is None:
            raise ValueError("Missing attention norm epsilon")
        factor = norm.weight.float() * (raw.float().square().mean() + eps).rsqrt()
        if hasattr(block, "layer_scalar"):
            factor = factor * block.layer_scalar.float()
        past = past * factor
    return past, cosine, (att.squeeze(1), val, W, factor)


class FeatureBank:
    """Extract mapped current states and prefix contributions in a frozen order."""

    def __init__(self, model, maps, heads):
        self.model, self.maps = model, maps
        self.order = tuple((int(j), int(h)) for j, h in heads)
        if not self.order or len(set(self.order)) != len(self.order):
            raise ValueError("Expected unique layer/head pairs")
        self.groups = defaultdict(list)
        for slot, (j, h) in enumerate(self.order):
            if j not in maps or not hasattr(model.layers[j], "self_attn"):
                raise ValueError(f"Layer {j} has no usable attention map")
            self.groups[j].append((slot, h))

    @torch.no_grad()
    def extract(self, ids, cache=None):
        """Read an unpadded prefix, or advance a populated KV cache by one token."""
        if ids.ndim != 2 or ids.size(0) != 1:
            raise ValueError("Expected input IDs with shape [1, tokens]")
        length = ids.size(1)
        if cache is not None:
            if length != 1:
                raise ValueError("A cached call requires exactly one current token")
            length += cache.get_seq_length(next(iter(self.groups)))
        if length < 2:
            raise ValueError("The readout needs an earlier token")
        with capture(self.model, self.groups) as (states, qkv, gates, raw):
            if cache is None:
                # Calling the decoder alone avoids an extra native vocabulary pass.
                self.model.forward(ids)
                output = None
            else:
                output = self.model._hf_model(
                    input_ids=ids,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )

        device = self.model._lm_head.weight.device
        width = self.model._lm_head.weight.size(1)
        h = torch.empty((len(self.order), width), device=device, dtype=torch.float32)
        c = torch.empty_like(h)
        checks = []
        for j, group in self.groups.items():
            writes, cosine, _ = decompose(
                self.model.layers[j], qkv[j], raw[j], gates.get(j), length
            )
            checks.append(transfer(cosine, device))
            slots, heads = zip(*group)
            # Repeated layers share a current state. Only their head write differs.
            matrix = self.maps[j]
            state = transfer(states[j], device).float()
            selected = transfer(writes[list(heads)], device)
            h[list(slots)] = rms(state[None] @ matrix.T)
            c[list(slots)] = rms(selected @ matrix.T)
        if not torch.stack(checks).gt(0.98).all():
            raise ValueError(
                "Reconstructed heads disagree with the native attention output"
            )
        return h, c, output


class PrefixLens:
    """One list per selected head, matching all eligible J++ block outputs."""

    def __init__(self, features, interaction):
        self.features = features
        self.interaction = interaction.eval().requires_grad_(False)
        self.projections = len(features.model.layers) - 1
        if len(features.order) != self.projections:
            raise ValueError("Head count must match the number of intermediate blocks")

    @torch.no_grad()
    def read(self, ids, excluded, cache=None):
        """Return masked logits [projections, vocabulary] and optional decoder output."""
        h, c, output = self.features.extract(ids, cache)
        vectors = self.interaction(h, c)
        if (
            not torch.isfinite(vectors).all()
            or (vectors.square().mean(1) <= 1e-14).any()
        ):
            raise ValueError("Invalid readout vector")
        logits = self.features.model.unembed(vectors)
        if logits.size(0) != self.projections:
            raise ValueError("Unexpected number of projections")
        return logits.index_fill_(1, excluded, -torch.inf), output

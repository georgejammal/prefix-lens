"""Residual Binding. Reuse one fixed head order per model for every prompt."""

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


class ResidualBinding(nn.Module):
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
        name = f"residual_binding_{id(observe)}"
        ALL_ATTENTION_FUNCTIONS[name] = observe
        stack.callback(ALL_ATTENTION_FUNCTIONS.__delitem__, name)
        for j in layers:
            block = model.layers[j]
            attn = block.self_attn
            if attn.config._attn_implementation != "sdpa":
                raise ValueError("Residual Binding requires SDPA")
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


def prefix_writes(block, qkv, raw, gate, length):
    """One earlier-position contribution per query head, in residual coordinates."""
    q, k, v = qkv
    attn = block.self_attn
    heads, _, dim = q.shape
    window = getattr(attn, "sliding_window", None)
    if k.size(1) != length or v.size(1) != length or (window and length > window):
        raise ValueError("Pass an unpadded prefix that fits the attention window")

    # The Qwen GQA cache stores one key/value head per query group.
    groups = attn.num_key_value_groups
    k, v = k.repeat_interleave(groups, 0), v.repeat_interleave(groups, 0)
    if k.shape != (heads, length, dim) or k.shape != v.shape:
        raise ValueError("Unexpected grouped attention layout")
    scores = (q.float() @ k.float().transpose(-2, -1)) * attn.scaling
    probs = scores.softmax(dim=-1)
    # The current key stays in the denominator. Only the value sum excludes it.
    past = (probs[:, :, :-1] @ v[:, :-1].float()).squeeze(1)
    full = (probs @ v.float()).squeeze(1)
    values = torch.stack((full, past))
    if gate is not None:
        values = values * gate

    # Splitting the columns of W_o preserves each head's separate write. These
    # are residual projections. There is no vocabulary lookup in this step.
    weight = attn.o_proj.weight.view(-1, heads, dim)
    full_writes, earlier = (
        torch.einsum("xhd,ohd->xho", values.to(v.dtype), weight).float().unbind()
    )
    agreement = torch.nn.functional.cosine_similarity(
        full_writes.sum(0), raw.float(), dim=0
    )
    if gate is None:
        # OLMo normalizes the sum of the heads. Every isolated head therefore
        # inherits the same divisor from the observed full attention output.
        norm = block.post_attention_layernorm
        divisor = (raw.float().square().mean() + norm.variance_epsilon).rsqrt()
        earlier = earlier * (norm.weight.float() * divisor)
    return earlier, agreement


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
            writes, cosine = prefix_writes(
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

    def __init__(self, features, binding):
        self.features = features
        self.binding = binding.eval().requires_grad_(False)
        self.projections = len(features.model.layers) - 1
        if len(features.order) != self.projections:
            raise ValueError("Head count must match the number of intermediate blocks")

    @torch.no_grad()
    def read(self, ids, excluded, cache=None):
        """Return masked logits [projections, vocabulary] and optional decoder output."""
        h, c, output = self.features.extract(ids, cache)
        vectors = self.binding(h, c)
        if (
            not torch.isfinite(vectors).all()
            or (vectors.square().mean(1) <= 1e-14).any()
        ):
            raise ValueError("Invalid readout vector")
        logits = self.features.model.unembed(vectors)
        if logits.size(0) != self.projections:
            raise ValueError("Unexpected number of projections")
        return logits.index_fill_(1, excluded, -torch.inf), output

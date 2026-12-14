"""Live current-query / cached-KV readout. No prior residuals or labels are used."""

from contextlib import contextmanager, ExitStack
from functools import partial
import numpy as np
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from hlens.device import gpu_transfer

BUDGETS = (50, 100, 150, 200, 300, 500, 750, 1000)
SEED = 2026121207


# Extract the current query, cached keys and values, then compare live execution, offline
# scores, interventions and suppression.


def rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-12).rsqrt()


def sample(n, blocks, length, index, budget=1000):
    # Match the earlier 10k bank and preserve the ordering for every nested prefix.
    rng = np.random.default_rng(SEED + index)
    shape = (n, len(blocks), length - 1)
    pool = int(np.prod(shape))
    order = rng.choice(pool, min(10000, pool), replace=False)
    i, j, t = np.unravel_index(order[: budget - 7], shape)
    return np.column_stack((i, np.asarray(blocks)[j], t + 1))


class Capture:
    """One worker, one model, one forward pass. Tap native SDPA after cache.update."""

    def __init__(self, model, current, sources, whole=False):
        self.model = model
        self.current = current
        self.sources = sources
        self.whole = whole
        self.states = {}
        self.gates = {}
        self.qkv = {}
        self.raw = {}

    def state(self, layer, module, inputs, output):
        x = output[0] if isinstance(output, tuple) else output
        self.states[layer] = x[0] if self.whole else x[0, -1:]

    def gate(self, layer, dim, module, inputs, output):
        self.gates[layer] = output[0, -1].view(-1, 2 * dim)[:, dim:].sigmoid()

    def attention_input(self, layer, module, inputs):
        self.raw[layer] = inputs[0][0, -1]

    @contextmanager
    def hooks(self):
        with ExitStack() as stack:
            for l in self.current:
                handle = self.model.layers[l].register_forward_hook(
                    partial(self.state, l)
                )
                stack.callback(handle.remove)
            if self.sources:
                original = ALL_ATTENTION_FUNCTIONS["sdpa"]

                def observe(module, query, key, value, *args, **kwargs):
                    l = module.layer_idx
                    if l in self.sources:
                        self.qkv[l] = (query[0, :, -1:], key[0], value[0])
                    return original(module, query, key, value, *args, **kwargs)

                ALL_ATTENTION_FUNCTIONS["sdpa"] = observe
                stack.callback(ALL_ATTENTION_FUNCTIONS.__setitem__, "sdpa", original)
                for l in self.sources:
                    block = self.model.layers[l]
                    a = block.self_attn
                    if a.q_proj.out_features == a.o_proj.in_features:
                        handle = (
                            block.post_attention_layernorm.register_forward_pre_hook(
                                partial(self.attention_input, l)
                            )
                        )
                    else:
                        handle = a.q_proj.register_forward_hook(
                            partial(self.gate, l, a.head_dim)
                        )
                    stack.callback(handle.remove)
            yield self

    def writes(self, layer, slots, length):
        # No padding. The current token can see all cached keys in these short prompts.
        block = self.model.layers[layer]
        a = block.self_attn
        q, k, v = self.qkv[layer]
        assert k.shape[1] == length and v.shape[1] == length
        assert not getattr(a, "sliding_window", None) or length <= a.sliding_window
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        groups = a.num_key_value_groups
        # One new score row per head, shared across every selected position.
        scores = (q.reshape(k.size(0), groups, -1) @ k.transpose(1, 2)) * a.scaling
        prob = scores.reshape(q.size(0), length).float().softmax(-1).to(v.dtype)
        indices = torch.as_tensor(slots, device=k.device, dtype=torch.long)
        values = (
            v.index_select(1, indices).transpose(0, 1).repeat_interleave(groups, dim=1)
        )
        if layer in self.gates:
            values = values * self.gates[layer]
        weighted = values * prob.index_select(1, indices).T.unsqueeze(-1)
        out = a.o_proj(weighted.flatten(1))
        if layer in self.raw:
            # OLMo normalizes the summed attention output. Every term shares its divisor.
            norm = block.post_attention_layernorm
            scale = (
                self.raw[layer].float().square().mean() + norm.variance_epsilon
            ).rsqrt()
            out = (out.float() * scale * norm.weight.float()).to(out.dtype)
        return out


def sites(anchors, coords):
    return sorted(set(anchors) | set(coords[:, 0].tolist())), sorted(
        set(coords[:, 1].tolist())
    )


def sources(capture, current, coords, length, device):
    values = {l: gpu_transfer(capture.states[l][-1:], device).float() for l in current}
    rows = {}
    # Project each distinct earlier contribution once, before gathering pairs.
    for l in capture.sources:
        lag = np.unique(coords[coords[:, 1] == l, 2])
        pieces = gpu_transfer(capture.writes(l, length - lag, length), device).float()
        values[l] = torch.cat((values[l], pieces)) if l in values else pieces
        start = int(l in current)
        rows.update({(l, int(t)): start + j for j, t in enumerate(lag)})
    return values, rows


def vectors(values, rows, coords, anchors, maps):
    # One matrix multiplication per used layer, including shared current and KV rows.
    parts = []
    offset = {}
    n = 0
    for l, x in values.items():
        offset[l] = n
        parts.append(x @ maps[l].T if maps is not None else x)
        n += len(x)
    z = torch.cat(parts)
    singles = z[[offset[l] for l in anchors]]
    if len(coords) == 0:
        return singles
    left = [offset[l] for l in coords[:, 0]]
    right = [offset[l] + rows[l, t] for l, t in coords[:, 1:]]
    unit = rms(z)
    return torch.cat((singles, 0.5 * unit[left] + 0.5 * unit[right]))

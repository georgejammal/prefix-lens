"""Prefix Lens for a single, unpadded cached decoding step on Qwen or OLMo."""

from contextlib import ExitStack, contextmanager
from copy import copy
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

SEED = 2026121207


def layer_pools(model, seven=False):
    """Return eligible current blocks and attention blocks, zero indexed."""
    config = model._hf_model.config.get_text_config()
    # There is no frozen map for the last block.
    current = list(range(len(model.layers) - 1))
    if seven:
        current = [len(model.layers) * k // 8 - 1 for k in range(1, 8)]
        if len(set(current)) != 7 or any(
            config.layer_types[j] != "full_attention" for j in current
        ):
            raise ValueError("Expected seven evenly spaced full-attention blocks")
    sources = [j for j in current if hasattr(model.layers[j], "self_attn")]
    return current, sources


def sample_pairs(current, sources, length, index, budget=1000):
    """Return distinct (i, j, lag) triples and a lookup for all budget draws."""
    if length < 2 or not current or not sources or budget < 1:
        raise ValueError("Need a positive budget, two tokens and nonempty layer pools")
    shape = (len(current), len(sources), length - 1)
    size = int(np.prod(shape))
    rng = np.random.default_rng(SEED + index)
    # The paper draws smaller budgets from the same initial random permutation.
    order = rng.choice(size, min(size, max(budget, 10_000)), replace=False)[:budget]
    a, b, lag = np.unravel_index(order, shape)
    coords = np.column_stack((np.asarray(current)[a], np.asarray(sources)[b], lag + 1))
    inverse = np.arange(budget)
    if size < budget:
        # Exhaust the entire pool before repeating. Reuse the first decode.
        lookup = np.empty(size, dtype=int)
        lookup[order] = np.arange(size)
        for start in range(size, budget, size):
            cycle = rng.choice(size, size, replace=False)[: budget - start]
            inverse[start : start + len(cycle)] = lookup[cycle]
    return coords, inverse


@contextmanager
def capture(model, coords):
    """Observe the current step without changing the model's attention output."""
    states, qkv, gates, raw = {}, {}, {}, {}

    def save_state(i, module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        states[i] = hidden[0, -1:]

    def save_gate(j, dim, module, args, output):
        # Qwen interleaves query and gate channels within each head.
        gates[j] = output[0, -1].view(-1, 2 * dim)[:, dim:].sigmoid()

    def save_raw(j, module, args):
        raw[j] = args[0][0, -1]

    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def observe(module, query, key, value, *args, **kwargs):
        # RoPE and the cache update have already happened here.
        qkv[module.layer_idx] = (query[0, :, -1:], key[0], value[0])
        return sdpa(module, query, key, value, *args, **kwargs)

    with ExitStack() as stack:
        # Only the selected modules dispatch to the temporary observer.
        name = f"prefix_lens_{id(observe)}"
        ALL_ATTENTION_FUNCTIONS[name] = observe
        stack.callback(ALL_ATTENTION_FUNCTIONS.__delitem__, name)
        for i in np.unique(coords[:, 0]):
            hook = model.layers[i].register_forward_hook(partial(save_state, i))
            stack.callback(hook.remove)
        for j in np.unique(coords[:, 1]):
            block = model.layers[j]
            attn = block.self_attn
            if attn.config._attn_implementation != "sdpa":
                raise ValueError("Prefix Lens expects the SDPA attention backend")
            stack.callback(setattr, attn, "config", attn.config)
            attn.config = copy(attn.config)
            attn.config._attn_implementation = name
            if attn.q_proj.out_features == attn.o_proj.in_features:
                hook = block.post_attention_layernorm.register_forward_pre_hook(
                    partial(save_raw, j)
                )
            else:
                hook = attn.q_proj.register_forward_hook(
                    partial(save_gate, j, attn.head_dim)
                )
            stack.callback(hook.remove)
        yield states, qkv, gates, raw


def contributions(block, qkv, positions, length, gate=None, raw=None):
    """One isolated attention write per earlier position, in residual coordinates."""
    attn = block.self_attn
    # q has [query_heads, 1, head_dim]. K and V may have fewer KV heads.
    # Project the sampled value, never the key or the attention weight by itself.
    q, k, v = qkv
    window = getattr(attn, "sliding_window", None)
    if k.size(1) != length or v.size(1) != length or (window and length > window):
        raise ValueError("The full prefix must fit in this attention window")
    groups = attn.num_key_value_groups
    # Normalize over every visible token, including the current one, before gathering.
    scores = (q.reshape(k.size(0), groups, -1) @ k.transpose(1, 2)) * attn.scaling
    prob = scores.reshape(q.size(0), length).float().softmax(-1).to(v.dtype)
    pos = torch.as_tensor(positions, device=k.device, dtype=torch.long)
    values = v.index_select(1, pos).transpose(0, 1).repeat_interleave(groups, dim=1)
    if gate is not None:
        values = values * gate
    weighted = values * prob.index_select(1, pos).T.unsqueeze(-1)
    write = attn.o_proj(weighted.flatten(1))
    if raw is not None:
        # OLMo normalizes the full sum. Use its shared divisor for each term.
        norm = block.post_attention_layernorm
        scale = (raw.float().square().mean() + norm.variance_epsilon).rsqrt()
        write = (write.float() * scale * norm.weight.float()).to(write.dtype)
    return write


def transfer(x, device):
    """Stage cross-GPU copies through host memory on the two-card Qwen setup."""
    dest = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    if x.is_cuda and dest.type == "cuda" and x.device != dest:
        return x.cpu().to(dest)
    return x.to(dest)


def pair_vectors(model, maps, captured, coords, length):
    """Transport each distinct source once and average in the shared space."""
    states, qkv, gates, raw = captured
    # Many draws share the same state i or write (j, lag). Store each source
    # once, transport it once, then gather the two rows for each sampled pair.
    rows, left, right = [], {}, {}
    offset = 0
    for j in sorted(states.keys() | qkv.keys()):
        matrix = maps[j]
        inputs = []
        if j in states:
            left[j] = offset
            inputs.append(transfer(states[j], matrix.device))
        if j in qkv:
            lags = np.unique(coords[coords[:, 1] == j, 2])
            writes = contributions(
                model.layers[j],
                qkv[j],
                length - 1 - lags,
                length,
                gates.get(j),
                raw.get(j),
            )
            for k, lag in enumerate(lags):
                right[j, lag] = offset + len(inputs) + k
            inputs.append(transfer(writes, matrix.device))
        mapped = torch.cat(inputs).float() @ matrix.T
        rows.append(mapped)
        offset += len(mapped)
    z = torch.cat(rows)
    # Without separate RMS scaling the larger residual can drown out an
    # informative but small attention write. Final model normalization comes later.
    unit = z * (z.square().mean(-1, keepdim=True) + 1e-12).rsqrt()
    a = [left[i] for i in coords[:, 0]]
    b = [right[j, lag] for j, lag in coords[:, 1:]]
    return 0.5 * unit[a] + 0.5 * unit[b]


@dataclass
class Readout:
    coords: np.ndarray
    inverse: np.ndarray
    vectors: torch.Tensor

    def logits(self, model, excluded, chunk=100):
        """Yield masked logits in chunks to bound vocabulary projection memory."""
        for batch in self.vectors.split(chunk):
            scores = model.unembed(batch).float()
            yield scores.index_fill_(1, excluded, -torch.inf)


@torch.no_grad()
def read_step(model, maps, token, cache, *, index=0, budget=1000, seven=False):
    """Advance the supplied KV cache by one token. No target is needed."""
    if token.shape != (1, 1):
        raise ValueError("Pass one current token and a populated prefix cache")
    current, sources = layer_pools(model, seven)
    length = cache.get_seq_length(sources[0]) + 1
    coords, inverse = sample_pairs(current, sources, length, index, budget)
    with capture(model, coords) as captured:
        output = model._hf_model(
            input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1
        )
    vectors = pair_vectors(model, maps, captured, coords, length)
    return output, Readout(coords, inverse, vectors)

"""Local multi-position instrumentation for teacher-forced copies."""

from contextlib import ExitStack, contextmanager
from copy import copy
from functools import partial
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


@contextmanager
def capture(model, layers, span):
    """Read the trailing queries after RoPE and cache update without changing SDPA."""
    states, qkv, gates, raw = {}, {}, {}, {}

    def save_state(j, module, inputs, output):
        x = output[0] if isinstance(output, tuple) else output
        states[j] = x[0, -span:]

    def save_gate(j, dim, module, inputs, output):
        # Qwen packs each query head next to its own gate channels.
        gates[j] = output[0, -span:].view(span, -1, 2 * dim)[:, :, dim:].sigmoid()

    def save_raw(j, module, inputs, output):
        raw[j] = output[0, -span:]

    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def observe(module, query, key, value, *args, **kwargs):
        qkv[module.layer_idx] = query[0, :, -span:], key[0], value[0]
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

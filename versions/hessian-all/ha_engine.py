"""Directional first and second derivatives of the actual decoder blocks."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
import json
from unittest.mock import patch
import torch
from torch.func import jvp
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5TextRotaryEmbedding,
)
from workspace_lens.lrp.lrp import apply_lrp_rules_for_mode

# Estimate directional curvature and token cross terms with Hessian vector products. The
# runner saves derivative batches for reuse across weight choices.


def argument_map(config, x):
    length = x.shape[1]
    position = torch.arange(length, device=x.device)[None, :]
    rope = Qwen3_5TextRotaryEmbedding(config, device=x.device)
    emb = rope(x, position[None].expand(3, 1, -1))
    mask = torch.full(
        (length, length), -torch.inf, device=x.device, dtype=x.dtype
    ).triu(1)[None, None]
    return position, emb, mask


def function(block, arguments):
    position, rope, causal = arguments
    mask = causal if block.block_type == "full_attention" else None

    def forward(x):
        return block(
            x,
            position_embeddings=rope,
            attention_mask=mask,
            position_ids=position,
            use_cache=False,
        )

    return forward


def jet(fn, x, v, a):
    # Differentiate (f(x), Df(x)v) along (v,a) to propagate through a suffix.
    def first(h, d):
        return jvp(fn, (h,), (d,))

    (value, first_derivative), (_, second_derivative) = jvp(first, (x, v), (v, a))
    return value, first_derivative, second_derivative


def source_vector(x, d, position):
    v = torch.zeros_like(x)
    v[:, position] = d
    return v


def token_pair(fn, x, now, earlier, t, lag):
    a = source_vector(x, now, t)
    b = source_vector(x, earlier, t - lag)

    def earlier_response(h):
        return jvp(fn, (h,), (b,))[1][:, t]

    first, mixed = jvp(earlier_response, (x,), (a,))
    return first, mixed


class PinnedBlocks:
    def __init__(self, snapshot):
        self.snapshot = Path(snapshot)
        self.cfg = AutoConfig.from_pretrained(
            snapshot, local_files_only=True
        ).text_config
        self.cfg._attn_implementation = "eager"
        self.weights = json.loads(
            (self.snapshot / "model.safetensors.index.json").read_text()
        )["weight_map"]

    def block(self, idx):
        prefix = f"model.language_model.layers.{idx}."
        mapping = {
            k[len(prefix) :]: (file, k)
            for k, file in self.weights.items()
            if k.startswith(prefix)
        }
        with torch.device("meta"):
            layer = Qwen3_5DecoderLayer(self.cfg, idx)
        state = {}
        for file in sorted({pair[0] for pair in mapping.values()}):
            with safe_open(
                self.snapshot / file, framework="pt", device="cpu"
            ) as reader:
                for name, (shard, key) in mapping.items():
                    if shard == file:
                        state[name] = reader.get_tensor(key).to(
                            "cuda", dtype=torch.float32
                        )
        layer.load_state_dict(state, strict=True, assign=True)
        return layer.eval().requires_grad_(False)


def _silu_for_derivatives(x, inplace=False):
    if inplace:
        raise ValueError("The pinned Qwen derivative graph requires out-of-place SiLU")
    return x * torch.sigmoid(x)


@contextmanager
def rules(block, mode):
    # CUDA's fused SiLU backward lacks the nested forward AD used by these jets.
    lrp = apply_lrp_rules_for_mode(block, "rlens") if mode == "lrp" else nullcontext()
    with patch.object(torch.nn.functional, "silu", _silu_for_derivatives), lrp:
        yield

"""No GPUs, network access or archived prompt states needed for these tests."""

import sys
from types import ModuleType
import numpy as np
import torch
from unittest.mock import patch
from proposals import pilot, grid, backgrounds, rms, select, order

torch.set_num_threads(1)
# Stub cluster-specific data access for shape and masking tests.
stub = ModuleType("score")
stub.weights = None
with patch.dict(sys.modules, {"score": stub}):
    from native import capture
    from routes import native_grid
    from experiment import hit_scores


def synthetic(m, T=9):
    if m == "qwen":
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5Attention as A,
            Qwen3_5TextConfig as Config,
            Qwen3_5RMSNorm as Norm,
            Qwen3_5TextRotaryEmbedding as Rot,
            apply_rotary_pos_emb as rot,
        )

        types = ["linear_attention"] * 64
        for i in range(3, 64, 4):
            types[i] = "full_attention"
        cfg = Config(
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            num_hidden_layers=64,
            layer_types=types,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [3, 3, 2],
            },
        )
        depths = [3, 7, 31, 59, 63]
    else:
        from transformers.models.olmo3.modeling_olmo3 import (
            Olmo3Attention as A,
            Olmo3Config as Config,
            Olmo3RMSNorm as Norm,
            Olmo3RotaryEmbedding as Rot,
            apply_rotary_pos_emb as rot,
        )

        types = [
            "full_attention" if i % 4 == 3 else "sliding_attention" for i in range(32)
        ]
        cfg = Config(
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=4,
            num_hidden_layers=32,
            layer_types=types,
        )
        depths = [1, 3, 15, 30, 31]
    cfg._attn_implementation = "eager"
    blocks = {
        l: (types[l], A(cfg, l).eval().bfloat16(), Norm(128).eval().bfloat16())
        for l in depths
    }
    n = len(types) - 1
    x = torch.randn(n, T, 128, dtype=torch.bfloat16)
    data = capture(x, (m == "qwen", Rot(cfg), blocks, rot), True)
    assert torch.allclose(data["graph"].sum(-1), torch.ones(len(blocks), T), atol=2e-5)
    assert not data["graph"].triu(1).any()
    assert data["min_cosine"] > 0.99
    return rms(x.transpose(0, 1).float()), data


@torch.no_grad()
def check():
    torch.manual_seed(13)
    for m in ["qwen", "olmo"]:
        z, extra = synthetic(m)
        T, L, D = z.shape
        maps = {k: torch.eye(D) for k in range(L)}
        bank = torch.randn(6, 2, L, D)
        pri, near = backgrounds(z, bank, 1)
        torch.testing.assert_close(pri, bank[[0, 2, 3, 4, 5]].mean(0))
        classes = list(pilot().values())
        checks = [grid(z, pri, near, c) for c in classes]
        for route in ["native", "value", "graph", "path", "peak", "reverse", "write"]:
            for pool in ["current", "write", "past", "coupled"]:
                checks.append(
                    native_grid(
                        z, pri, near, extra, maps, "jpp", dict(kind=route, pool=pool)
                    )
                )
        for v, meta in checks:
            assert v.shape == (200, D) and v.isfinite().all()
            torch.testing.assert_close(v[:7], z[-1, order(L)[:7]])
            ids = (v @ torch.randn(D, 1111)).topk(10).indices.numpy()
            chosen = select(ids)
            assert len(set(chosen)) == 100 and chosen[:7].tolist() == list(range(7))
            assert np.all(
                np.diff(
                    hit_scores(
                        {"ids": ids[None], "chosen": chosen[None]},
                        {"a": [ids[0, 3]], "b": [ids[-1, 0]]},
                    )[0]
                )
                >= 0
            )
        print(
            "PASS",
            m,
            len(checks),
            "variants, native BF16 attention and writes",
            extra["min_cosine"],
        )


if __name__ == "__main__":
    check()

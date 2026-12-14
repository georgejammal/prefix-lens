import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from ha_engine import (
    Qwen3_5DecoderLayer,
    argument_map,
    function,
    jet,
    token_pair,
    rules,
)

torch.manual_seed(1)
cfg = Qwen3_5TextConfig(
    hidden_size=32,
    intermediate_size=48,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=1,
    head_dim=16,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    linear_num_key_heads=2,
    linear_num_value_heads=2,
    layer_types=["linear_attention", "full_attention"],
    rope_parameters={
        "rope_type": "default",
        "rope_theta": 10000,
        "partial_rotary_factor": 1.0,
        "mrope_section": [2, 2, 2],
    },
)
cfg._attn_implementation = "eager"
dev = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(2, 15, 32, device=dev)
args = argument_map(cfg, x)
for k in range(2):
    block = Qwen3_5DecoderLayer(cfg, k).to(dev).requires_grad_(False).eval()
    if k == 0:
        block.linear_attn.A_log.zero_()
        block.linear_attn.dt_bias.zero_()
    f = function(block, args)
    u = torch.randn_like(x) * 0.1
    v = torch.randn_like(x) * 0.1
    for mode in ("plain", "lrp"):
        with rules(block, mode):
            base, d, h = jet(f, x, u, torch.zeros_like(u))
            first, mixed = token_pair(f, x, u[:, 8], v[:, 7], 8, 1)
            assert all(torch.isfinite(w).all() for w in (base, d, h, first, mixed))
            assert h.norm() > 0 and mixed.norm() > 0
            if mode == "plain":
                eps = 0.08
                fd = (f(x + eps * u) - 2 * base + f(x - eps * u)) / eps**2
                assert (fd - h).norm() / h.norm() < 0.1
        print("passed", k, mode, flush=True)

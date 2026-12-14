"""Check the replayed transport, higher derivatives and stop-gradient semantics."""

import argparse
import itertools
import json
import time
from contextlib import contextmanager
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd
import torch
from torch.func import jvp, jacrev, grad, vmap
from torch.nn.attention import sdpa_kernel, SDPBackend
from transformers import Qwen3Config, Qwen3ForCausalLM
import jlens
from hlens.graph import TransportGraph, Directions
from workspace_lens.lrp.lrp import LrpRuleConfig, apply_lrp_rules
from workspace_lens.tests.tiny_qwen import ByteVocabTokenizer


def tiny():
    config = Qwen3Config(
        hidden_size=16,
        intermediate_size=36,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=128,
        max_position_embeddings=64,
    )
    config._attn_implementation = "sdpa"
    return jlens.from_hf(
        Qwen3ForCausalLM(config).double().eval().requires_grad_(False),
        ByteVocabTokenizer(),
    )


@contextmanager
def precision_norms(model):
    # The stock implementation explicitly casts activations to fp32. Use the identical
    # RMS formula in the input dtype for the strict fp64 finite-difference reference.
    def norm(module, x):
        return (
            module.weight
            * x
            * torch.rsqrt(x.square().mean(-1, keepdim=True) + module.variance_epsilon)
        )

    mods = [m for m in model._hf_model.modules() if type(m).__name__ == "Qwen3RMSNorm"]
    for m in mods:
        assert "forward" not in m.__dict__
        m.forward = MethodType(norm, m)
    try:
        yield
    finally:
        for m in mods:
            del m.__dict__["forward"]


def normrel(a, b):
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def fit_slope(values):
    x, y = np.log2([2**-n for n in range(3, 9)]), np.log2(values)
    m, b = np.polyfit(x, y, 1)
    return float(m), float(
        1 - ((y - m * x - b) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    )


def reference(model, seed, n):
    rows = []
    with precision_norms(model):
        for i in range(n):
            layer = i % 3
            graph = TransportGraph(model, torch.randint(0, 128, (1, 10)), layer, skip=1)
            s = 1 + i % 7
            h = graph.base[0, s]
            f = graph.derivatives(s)
            v = torch.randn_like(h)
            v = v / v.norm() * h.norm()
            cot = torch.randn_like(h)
            first, second = f.jvp(h, v), f.d2(h, v)

            # Independent 3-point finite differences with Richardson cancellation.
            def fd(e):
                return (
                    f.function(h + e * v) - 2 * f.function(h) + f.function(h - e * v)
                ) / e**2

            fd2 = (4 * fd(0.001) - fd(0.002)) / 3
            closure = lambda x: (f.function(x) * cot).sum()
            reverse2 = grad(lambda x: (grad(closure)(x) * v).sum())(h)
            expected = float(cot @ second)
            directional = float(v @ reverse2)
            scale = max(float(cot.norm() * second.norm()), 1e-20)
            y0 = f.function(h)
            err1, err2 = [], []
            for power in range(3, 9):
                a = 2**-power
                delta = f.function(h + a * v) - y0
                err1.append(float((delta - a * first).norm()))
                err2.append(float((delta - a * first - a * a * second / 2).norm()))
            slope1, r21 = fit_slope(err1)
            slope2, r22 = fit_slope(err2)
            rows.append(
                dict(
                    seed=seed,
                    case=i,
                    layer=layer,
                    position=s,
                    fd_rel=normrel(fd2, second),
                    reverse_error=abs(directional - expected) / scale,
                    hvp_rel=normrel(f.hvp(h, v, cot), reverse2),
                    slope1=slope1,
                    slope2=slope2,
                    r21=r21,
                    r22=r22,
                    replay_rel=normrel(graph.suffix(graph.base), graph.target),
                )
            )
    return pd.DataFrame(rows)


def stock(model, n):
    rows = []
    for i in range(n):
        graph = TransportGraph(model, torch.randint(0, 128, (1, 10)), i % 3, skip=1)
        s = 1 + i % 7
        h = graph.base[0, s]
        v = torch.randn_like(h)
        v = v / v.norm() * h.norm()
        u = torch.randn_like(h)
        u = u / u.norm() * h.norm()
        cot = torch.randn_like(h)
        plain, patched = graph.derivatives(s), graph.derivatives(s, "rlens")
        true, frozen = plain.d2(h, v), patched.d2(h, v)
        rebuilt = patched.d2_fd(h, v, 0.001)
        fuv = u @ patched.hvp(h, v, cot)
        fvu = v @ patched.hvp(h, u, cot)
        ruv = u @ patched.rebuilt_gradient_direction(h, v, cot, 0.001)
        rvu = v @ patched.rebuilt_gradient_direction(h, u, cot, 0.001)
        puv = u @ plain.hvp(h, v, cot)
        pvu = v @ plain.hvp(h, u, cot)
        scale = float(u.norm() * v.norm() * cot.norm())
        rows.append(
            dict(
                case=i,
                layer=i % 3,
                position=s,
                adjoint_error=float(
                    abs(cot @ patched.jvp(h, v) - v @ patched.vjp(h, cot))
                )
                / (float(cot.norm() * patched.jvp(h, v).norm()) + 1e-30),
                replay_rel=normrel(graph.suffix(graph.base), graph.target),
                frozen_vs_true=normrel(frozen, true),
                frozen_vs_rebuilt=normrel(frozen, rebuilt),
                rebuilt_vs_true=normrel(rebuilt, true),
                cosine_frozen_rebuilt=float(
                    torch.nn.functional.cosine_similarity(frozen, rebuilt, dim=0)
                ),
                plain_sym=float(abs(puv - pvu)) / scale,
                frozen_sym=float(abs(fuv - fvu)) / scale,
                rebuilt_sym=float(abs(ruv - rvu)) / scale,
            )
        )
    return pd.DataFrame(rows)


def diagnostics(model):
    rows = []
    graph = TransportGraph(model, torch.randint(0, 128, (1, 10)), 0, skip=1)
    s = 3
    h = graph.base[0, s]
    v = torch.randn_like(h)
    v = v / v.norm() * h.norm()
    for flags in itertools.product((False, True), repeat=3):
        cfg = LrpRuleConfig(
            ln_rule=flags[0], identity_rule=flags[1], half_rule=flags[2]
        )
        f = Directions(
            lambda x: graph.G(x, s), lambda: apply_lrp_rules(model._hf_model, cfg)
        )
        rows.append(
            dict(
                ln=flags[0],
                identity=flags[1],
                half=flags[2],
                d2_norm=float(f.d2(h, v).norm()),
            )
        )
    f = graph.derivatives(s)
    directions = torch.randn(3, *v.shape, dtype=v.dtype)
    by_loop = torch.stack([f.d2(h, d) for d in directions])
    batched = vmap(lambda d: f.d2(h, d))(directions)

    # Same target set for both source positions and the combined perturbation.
    def source_pair(x):
        return graph.suffix(x)[0, graph.keep].sum(0)

    a, b = torch.zeros_like(graph.base), torch.zeros_like(graph.base)
    a[:, s] = v
    b[:, s + 1] = directions[1] * v.norm() / directions[1].norm()

    def d2(tangent):
        return jvp(
            lambda x: jvp(source_pair, (x,), (tangent,))[1], (graph.base,), (tangent,)
        )[1]

    self_terms = d2(a) + d2(b)
    return (
        rows,
        float((d2(a + b) - self_terms).norm() / self_terms.norm()),
        normrel(batched, by_loop),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=30)
    args = p.parse_args()
    out = args.out
    start = time.monotonic()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    with sdpa_kernel(SDPBackend.MATH):
        model = tiny()
        ref = reference(model, 0, args.n)
        raw = stock(model, args.n)
        rules, cross, batch_error = diagnostics(model)
    h = torch.randn(12, dtype=torch.float64)
    v = torch.randn_like(h)
    toy = jvp(lambda x: x * x.sigmoid().detach(), (h,), (v,))[1]
    summaries = {
        "V0": (
            raw,
            {
                "toy_error": normrel(toy, v * h.sigmoid()),
                "max_stock_adjoint_error": raw.adjoint_error.max(),
                "stock_strict_pass": bool(raw.adjoint_error.max() < 1e-10),
                "stock_fp32_tolerance_pass": bool(raw.adjoint_error.max() < 1e-6),
            },
        ),
        "V1": (
            ref,
            {
                "pass": bool(ref.fd_rel.max() < 1e-6),
                "max_fd_relative_error": ref.fd_rel.max(),
                "replay_error": ref.replay_rel.max(),
            },
        ),
        "V2": (
            ref,
            {
                "pass": bool(max(ref.hvp_rel.max(), ref.reverse_error.max()) < 1e-6),
                "max_hvp_row_error": ref.hvp_rel.max(),
                "max_reverse_contraction_error": ref.reverse_error.max(),
            },
        ),
        "V3": (
            ref,
            {
                "pass": bool(
                    ((ref.slope1 - 2).abs() < 0.2).all()
                    and ((ref.slope2 - 3).abs() < 0.2).all()
                    and min(ref.r21.min(), ref.r22.min()) > 0.99
                ),
                "median_linear_slope": ref.slope1.median(),
                "median_quadratic_slope": ref.slope2.median(),
                "minimum_r_squared": min(ref.r21.min(), ref.r22.min()),
            },
        ),
        "V4": (
            raw,
            {
                "median_relative_error_frozen_vs_rebuilt": raw.frozen_vs_rebuilt.median(),
                "median_cosine_frozen_vs_rebuilt": raw.cosine_frozen_rebuilt.median(),
            },
        ),
        "V5": (
            pd.DataFrame(rules),
            {
                "rule_combinations": len(rules),
                "scope": "one dense tiny-model case; no detached-attention arm",
            },
        ),
        "V6": (
            raw,
            {
                "median_rebuilt_asymmetry": raw.rebuilt_sym.median(),
                "median_frozen_asymmetry": raw.frozen_sym.median(),
                "median_plain_asymmetry": raw.plain_sym.median(),
            },
        ),
        "V7": (
            None,
            {"cross_over_self_ratio": cross, "scope": "one two-source-position test"},
        ),
        "V8": (
            None,
            {"vmap_vs_loop_error": batch_error, "pass": bool(batch_error < 1e-5)},
        ),
    }
    for key, (data, metrics) in summaries.items():
        d = out / key / "tiny"
        d.mkdir(parents=True, exist_ok=True)
        if data is not None:
            data.to_csv(d / "raw.csv", index=False)
        (d / "result.json").write_text(
            json.dumps(
                dict(
                    model="random dense Qwen3, d=16, layers=4",
                    seed=0,
                    dtype="fp64; stock norms retain upstream fp32 casts; strict reference norms preserve fp64",
                    backend="math SDPA",
                    torch=str(torch.__version__),
                    wall_seconds_shared=time.monotonic() - start,
                    **metrics,
                ),
                indent=2,
            )
            + "\n"
        )
    print({k: v[1] for k, v in summaries.items()})


if __name__ == "__main__":
    main()

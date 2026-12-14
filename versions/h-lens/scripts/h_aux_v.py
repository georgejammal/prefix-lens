"""Exercise the upstream tiny fixtures, precision limit, attention detach, and row cost."""

import argparse, json, time
from contextlib import contextmanager
from pathlib import Path
from types import MethodType
import pandas as pd
import torch
from torch.func import vjp, vmap
import jlens
from h_verify import tiny
from h_prepare import metadata
from hlens.graph import TransportGraph
from hlens.attn_detach import detached_attention
from workspace_lens.lrp.lrp import (
    apply_lrp_rules,
    LrpRuleConfig,
    apply_lrp_rules_for_mode,
)
from workspace_lens.tests.tiny_qwen import ByteVocabTokenizer, wrap_tiny_qwen3_5
from workspace_lens.tests.tiny_gemma_olmo import build_tiny_olmo3
from workspace_lens import get_hf_model


@contextmanager
def precise_frozen_norms(model):
    mods = []
    for name, m in model._hf_model.named_modules():
        if type(m).__name__ != "Qwen3RMSNorm":
            continue

        def forward(module, x, freeze=".self_attn." not in name):
            scale = torch.rsqrt(
                x.square().mean(-1, keepdim=True) + module.variance_epsilon
            )
            return module.weight * x * (scale.detach() if freeze else scale)

        m.forward = MethodType(forward, m)
        mods.append(m)
    try:
        with apply_lrp_rules(
            model._hf_model, LrpRuleConfig(identity_rule=True, half_rule=True)
        ):
            yield
    finally:
        for m in mods:
            del m.__dict__["forward"]


def small(root):
    torch.manual_seed(62)
    torch.set_num_threads(1)
    results = []
    for name, make in [
        ("upstream-tiny-qwen3.5", wrap_tiny_qwen3_5),
        (
            "upstream-tiny-olmo3",
            lambda: jlens.from_hf(build_tiny_olmo3(), ByteVocabTokenizer()),
        ),
    ]:
        try:
            m = make()
            m._hf_model.set_attn_implementation("eager")
            g = TransportGraph(m, torch.randint(1, 60, (1, 10)), 0, skip=1)
            h = g.base[0, 3]
            v = torch.randn_like(h)
            u = torch.randn_like(h)
            f = g.derivatives(3, "rlens")
            a = float(u @ f.jvp(h, v))
            b = float(v @ f.vjp(h, u))
            d = f.d2(h, v)
            results.append(
                dict(
                    model=name,
                    relative_adjoint=abs(a - b) / max(abs(a), abs(b), 1e-9),
                    finite_nested=bool(torch.isfinite(d).all()),
                    replay_absmax=float((g.target - g.suffix(g.base)).abs().max()),
                )
            )
        except (RuntimeError, NotImplementedError, ValueError) as exc:
            results.append(dict(model=name, error=str(exc)))
    m = tiny()
    g = TransportGraph(m, torch.randint(1, 100, (1, 10)), 0, skip=1)
    h = g.base[0, 3]
    tests = []
    with precise_frozen_norms(m):
        f = g.derivatives(3)
        for i in range(30):
            u, v = torch.randn_like(h), torch.randn_like(h)
            du = f.jvp(h, v)
            tests.append(
                float(abs(u @ du - v @ f.vjp(h, u)))
                / (float(u.norm() * du.norm()) + 1e-30)
            )
    d = root / "V0/fixtures"
    d.mkdir(parents=True, exist_ok=True)
    (d / "result.json").write_text(
        json.dumps(
            {
                "fixtures": results,
                "precise_reference_adjoint_max": max(tests),
                "n_directions": 30,
                "strict_reference_pass": max(tests) < 1e-10,
            },
            indent=2,
        )
    )


def attention(model, texts, root, tag, a):
    model._hf_model.set_attn_implementation("eager")
    rows = []
    cost = []
    for l in (
        [i * model.n_layers // 8 for i in range(1, 8)] if tag != "tiny" else [0, 1, 2]
    ):
        ids = texts if tag == "tiny" else model.encode(texts[0], max_length=128)
        s = 3 if tag == "tiny" else 22
        g = TransportGraph(model, ids, l, skip=1 if tag == "tiny" else 16)
        h = g.base[0, s]
        v = torch.randn_like(h)
        v = v / v.norm() * h.norm()
        f = g.derivatives(s, "rlens")
        before = g.G(h, s)
        plain = g.derivatives(s).d2(h, v)
        frozen = f.d2(h, v)
        with detached_attention():
            after = g.G(h, s)
            removed = f.d2(h, v)
        rows.append(
            dict(
                layer=l,
                forward_absmax=float((after - before).abs().max()),
                plain=float(plain.norm()),
                rlens=float(frozen.norm()),
                rlens_attention_detached=float(removed.norm()),
                relative_to_rlens=float(removed.norm() / frozen.norm()),
            )
        )
        if tag != "tiny":
            for B in (128, 64, 16):
                try:
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                    t = time.monotonic()
                    with apply_lrp_rules_for_mode(model, "rlens"):
                        _, pull = vjp(lambda x: g.G(x, s), h)
                        rows_cot = torch.eye(h.numel(), device=h.device)[:B]
                        rv = vmap(lambda z: pull(z)[0])(rows_cot)
                    torch.cuda.synchronize()
                    cost.append(
                        dict(
                            layer=l,
                            rows=B,
                            seconds=time.monotonic() - t,
                            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                            oom=False,
                        )
                    )
                    break
                except torch.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    cost.append(dict(layer=l, rows=B, oom=True))
    d = root / "V5" / tag
    d.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(d / "attention-detach.csv", index=False)
    if cost:
        d = root / "V10" / tag
        d.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(cost).to_csv(d / "vjp-cost.csv", index=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--model")
    a = p.parse_args()
    if a.model:
        torch.manual_seed(62)
        m = get_hf_model(a.model, attn_implementation="eager")
        m._hf_model.float().eval().requires_grad_(False)
        attention(
            m,
            json.loads((a.out.parent / "artifacts/prompts.json").read_bytes()),
            a.out,
            a.model.split("/")[-1],
            a,
        )
    else:
        from torch.nn.attention import sdpa_kernel, SDPBackend

        with sdpa_kernel(SDPBackend.MATH):
            small(a.out)
            m = tiny()
            attention(m, torch.randint(1, 100, (1, 10)), a.out, "tiny", a)


if __name__ == "__main__":
    main()

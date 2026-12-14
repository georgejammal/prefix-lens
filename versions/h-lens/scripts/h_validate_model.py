"""Precision, replay, AD semantics, target sums and cost on a trained checkpoint."""

import argparse
import itertools
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.func import jvp, vmap
from hlens.graph import Directions, TransportGraph
from h_prepare import metadata
from h_full import compute_batch
from workspace_lens import get_hf_model
from workspace_lens.lrp.lrp import LrpRuleConfig, apply_lrp_rules


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--pairs", type=int, default=50)
    p.add_argument("--root", default="..")
    args = p.parse_args()
    start = time.monotonic()
    root = Path(args.root).resolve()
    tag = args.model.split("/")[-1]
    torch.manual_seed(9)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = get_hf_model(args.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    texts = json.loads((root / "artifacts/prompts.json").read_bytes())[:64]
    ids = [model.encode(text, max_length=128) for text in texts]
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    candidates = [(i, s) for i, x in enumerate(ids) for s in range(16, x.shape[1] - 1)]
    rng = torch.Generator().manual_seed(9)
    chosen = [
        candidates[j]
        for j in torch.randperm(len(candidates), generator=rng).tolist()[: args.pairs]
    ]
    base_id = ids[chosen[0][0]]
    ref = TransportGraph(model, base_id, layers[0]).target.float()
    model._hf_model.set_attn_implementation("eager")
    eager = TransportGraph(model, base_id, layers[0]).target.float()
    attention = {
        "bf16_sdpa_vs_eager_relative": rel(eager, ref),
        "bf16_sdpa_vs_eager_absmax": float((ref - eager).abs().max()),
    }
    rows = {k: [] for k in ("V4", "V5", "V6", "V7", "V8", "V9", "V10")}
    cache = {}

    def write(k):
        d = root / "results" / k / tag
        d.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(rows[k]).to_csv(d / "raw.csv", index=False)
        ms = {
            **metadata(args.model, model, start, args),
            **attention,
            "n_rows": len(rows[k]),
            "run_dtype": "see raw table",
        }
        (d / "result.json").write_text(json.dumps(ms, indent=2))

    def timed(f):
        torch.cuda.synchronize()
        t = time.monotonic()
        v = f()
        torch.cuda.synchronize()
        return v, time.monotonic() - t

    for precision in ("fp32", "bf16", "tf32"):
        if precision == "bf16":
            model._hf_model.bfloat16()
        else:
            model._hf_model.float()
        torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
        for i, (prompt, s) in enumerate(chosen if precision == "fp32" else chosen[:30]):
            for l in layers:
                graph = TransportGraph(model, ids[prompt], l)
                h = graph.base[0, s]
                gen = torch.Generator(device=h.device).manual_seed(1000 * i + l)
                v, u, cot = [
                    torch.randn(h.shape, device=h.device, generator=gen)
                    for _ in range(3)
                ]
                v = (
                    v
                    / v.norm()
                    * (h.float().norm() if precision == "fp32" else cache[i, l][1])
                ).to(h)
                u = (u / u.norm() * v.float().norm()).to(h)
                cot = (cot / cot.norm()).to(h)
                patched = graph.derivatives(s, "rlens")
                plain = graph.derivatives(s)
                second, cost = timed(lambda: patched.d2(h, v))
                key = (i, l)
                if precision != "fp32":
                    rows["V9"].append(
                        dict(
                            i=i,
                            prompt=prompt,
                            s=s,
                            layer=l,
                            precision=precision,
                            error=rel(second, cache[key][0].to(h.device)),
                        )
                    )
                    continue
                cache[key] = (second.detach().cpu(), float(h.norm()))
                true = plain.d2(h, v)
                rebuilt = patched.d2_fd(h, v, 0.003)
                rows["V4"].append(
                    dict(
                        i=i,
                        prompt=prompt,
                        s=s,
                        layer=l,
                        frozen_rebuilt=rel(second, rebuilt),
                        frozen_true=rel(second, true),
                        rebuilt_true=rel(rebuilt, true),
                        cos_frozen_rebuilt=float(
                            torch.nn.functional.cosine_similarity(
                                second, rebuilt, dim=0
                            )
                        ),
                    )
                )
                if i < 12:
                    a = u @ patched.rebuilt_gradient_direction(h, v, cot, 0.003)
                    b = v @ patched.rebuilt_gradient_direction(h, u, cot, 0.003)
                    c = u @ plain.hvp(h, v, cot)
                    d = v @ plain.hvp(h, u, cot)
                    e = u @ patched.hvp(h, v, cot)
                    f = v @ patched.hvp(h, u, cot)
                    rows["V6"].append(
                        dict(
                            i=i,
                            layer=l,
                            rebuilt_uv=float(a),
                            rebuilt_vu=float(b),
                            plain_uv=float(c),
                            plain_vu=float(d),
                            frozen_uv=float(e),
                            frozen_vu=float(f),
                        )
                    )
                if i < 2:
                    jv, tj = timed(lambda: patched.jvp(h, v))
                    vs = torch.stack([v, u])
                    batched, tb = timed(lambda: compute_batch(patched, h, vs, "rlens"))
                    rows["V8"].append(
                        dict(
                            i=i,
                            layer=l,
                            batch_vs_loop=rel(
                                batched, torch.stack([second, patched.d2(h, u)])
                            ),
                        )
                    )
                    rows["V10"].append(
                        dict(
                            i=i,
                            layer=l,
                            seq_len=ids[prompt].shape[1],
                            d2_seconds=cost,
                            jvp_seconds=tj,
                            d2_batch2_seconds=tb,
                            peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                        )
                    )
                    if s + 1 < ids[prompt].shape[1] - 1:
                        av = torch.zeros_like(graph.base)
                        bv = torch.zeros_like(graph.base)
                        av[:, s] = v
                        bv[:, s + 1] = u

                        def G(x):
                            return graph.suffix(x)[0, graph.keep].sum(0)

                        def D(t):
                            return jvp(
                                lambda x: jvp(G, (x,), (t,))[1], (graph.base,), (t,)
                            )[1]

                        selfterm = D(av) + D(bv)
                        rows["V7"].append(
                            dict(
                                i=i, layer=l, cross_over_self=rel(D(av + bv), selfterm)
                            )
                        )
                if i == 0:
                    for flags in itertools.product((False, True), repeat=3):
                        cfg = LrpRuleConfig(
                            ln_rule=flags[0], identity_rule=flags[1], half_rule=flags[2]
                        )
                        f = Directions(
                            lambda x: graph.G(x, s),
                            lambda: apply_lrp_rules(model._hf_model, cfg),
                        )
                        rows["V5"].append(
                            dict(
                                layer=l,
                                ln=flags[0],
                                identity=flags[1],
                                half=flags[2],
                                norm=float(f.d2(h, v).norm()),
                                relative_to_plain=float(
                                    f.d2(h, v).norm() / true.norm()
                                ),
                            )
                        )
            if i in (0, 1, 4, 11, 29, len(chosen) - 1):
                for k in rows:
                    if rows[k]:
                        write(k)
                print("validated", precision, i + 1, flush=True)
    for k in rows:
        write(k)


if __name__ == "__main__":
    main()

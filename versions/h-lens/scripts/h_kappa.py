"""Validate a Hutchinson estimator of vector-valued Hessian Frobenius energy."""

import json
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.func import jacrev, jvp, vmap
from torch.nn.attention import sdpa_kernel, SDPBackend
from h_verify import tiny
from hlens.graph import TransportGraph
from workspace_lens.lrp.lrp import apply_lrp_rules_for_mode


def main():
    torch.manual_seed(11)
    torch.set_num_threads(1)
    start = time.monotonic()
    model = tiny()
    d = Path(sys.argv[1]) / "V11" / "tiny"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    with sdpa_kernel(SDPBackend.MATH):
        for i in range(200):
            layer = i % 3
            s = 1 + i % 7
            graph = TransportGraph(model, torch.randint(0, 128, (1, 10)), layer, skip=1)
            h = graph.base[0, s]
            f = lambda x: graph.G(x, s)
            with apply_lrp_rules_for_mode(model, "rlens"):
                all_rows = jacrev(jacrev(f))(h)
                exact = float(all_rows.square().sum())
                us, vs = (2 * torch.randint(0, 2, (2, 8, h.numel())) - 1).to(h)

                def mixed(u, v):
                    return jvp(lambda x: jvp(f, (x,), (u,))[1], (h,), (v,))[1]

                samples = vmap(mixed)(us, vs).square().sum(-1)
            rows.append(
                dict(
                    case=i,
                    layer=layer,
                    exact=exact,
                    **{f"k{k}": float(samples[:k].mean()) for k in (1, 2, 4, 8)},
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(d / "raw.csv", index=False)
    correlations = {
        str(k): float(df.exact.rank().corr(df[f"k{k}"].rank())) for k in (1, 2, 4, 8)
    }
    groups = {
        str(layer): {
            str(k): float(g.exact.rank().corr(g[f"k{k}"].rank())) for k in (1, 2, 4, 8)
        }
        for layer, g in df.groupby("layer")
    }
    (d / "result.json").write_text(
        json.dumps(
            dict(
                model="tiny Qwen3 d=16",
                semantics="AD-frozen",
                method="independent unnormalized Rademacher tangent pairs; squared mixed-Hessian output norm",
                estimand="sum of squared Frobenius norms of output Hessian matrices",
                seed=11,
                n=200,
                spearman=correlations,
                per_layer_spearman=groups,
                wall_seconds=time.monotonic() - start,
                passed=any(v >= 0.8 for v in correlations.values()),
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

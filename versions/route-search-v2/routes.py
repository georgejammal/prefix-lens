"""Use the model's own within-head associations to pool visible prefix states.
Route probabilities have shape [layer, head, token]. Rows of graph are causal.
"""

import json, sys, torch
from methods import rms
from proposals import adjusted, grid, LENSES
from experiment import prep, run_fit
from source_data import OUT


# Evaluate fixed routes, query-dependent retrieval, learned rankers, feedback, lexical
# controls and methods that skip repeated output tokens.


def fields(extra, maps, lens):
    if "fields" in extra:
        return extra["fields"]
    att = extra["last"]
    graph = extra["graph"]
    power = att * extra["vnorm"]
    # Keep a residual self-loop when following multi-block paths backwards.
    eye = torch.eye(graph.shape[1], device=graph.device)
    flow = eye[-1]
    roll = []
    for layer in reversed(graph.unbind(0)):
        flow = 0.5 * (flow + flow @ layer)
        roll.append(flow)
    writes = extra["write"].float()
    strengths = writes.norm(dim=-1)
    info = dict(
        native=att.mean(1),
        peak=att.amax(1),
        value=power.mean(1),
        write=strengths,
        graph=torch.stack(roll[::-1]),
        reverse=extra["reverse"].softmax(-1).mean(1),
    )
    info["path"] = torch.stack([g[-1] @ g for g in graph])
    extra["fields"] = info
    return info


def native_grid(z, prior, near, extra, maps, lens, cfg):
    T, L, D = z.shape
    dev = z.device
    # The last block has no fitted J++ map. Use the preceding output as each
    # routing block's key-aligned source, including when the final block routes.
    depth = torch.tensor(extra["layers"], device=dev) - 1
    nr = cfg.get("current", 24)
    n = 200 - nr
    base = cfg.get("base", {})
    v, trace = grid(z, prior, near, base | {"current": nr})
    zz = adjusted(
        z, near if base.get("bg") == "near" else prior, base.get("center", 0.0)
    )
    vals = fields(extra, maps, lens)
    kind = cfg["kind"]
    mass = vals[kind].clamp_min(1e-20)
    # Compare relative attention across depth, conditioning on the older token.
    pos = trace[nr:, 1].long()
    low = trace[nr:, 2].long()
    if cfg.get("resample", False):
        # A deterministic stratified proposal in token space. Retain a uniform floor.
        importance = mass[:, :-1]
        importance = (importance / importance.sum(-1, keepdim=True)).mean(0)
        cdf = (0.5 * importance + 0.5 / (T - 1)).cumsum(0)
        u = ((torch.arange(n, device=dev) + 0.5) * 0.61803398875) % 1.0
        pos = torch.searchsorted(cdf, u).clamp_max(T - 2)
    raw = mass[:, pos].T.log()
    allowed = depth[None, :] > low[:, None]
    # The final native block uses source L-1; grid never anchors there.
    logits = (raw * cfg.get("power", 1.0)).masked_fill(~allowed, -torch.inf)
    alpha = logits.softmax(-1)
    past = zz[pos, low]
    cur = zz[-1, depth]
    route = cfg.get("pool", "current")
    if route == "current":
        ctx = alpha @ cur
    elif route == "coupled":
        sim = (past @ cur.T) / D
        alpha = (logits + sim / 0.08).softmax(-1)
        ctx = alpha @ cur
    elif route == "write":
        key = "transported_" + lens
        if key not in extra:
            value = extra["write"].float()
            # The attended write occurs inside layer j. Only use it when we
            # have an output map at that layer. Exclude the unprobed last block.
            eligible = [j for j in extra["layers"] if j < L]
            assert eligible == extra["layers"][:-1]
            value = value[:-1]
            if lens == "jpp":
                value = torch.stack(
                    [x @ maps[j].T for x, j in zip(value, eligible, strict=True)]
                )
            extra[key] = rms(value).transpose(0, 1)
        # A constant fallback for anchors above the last available write.
        usable = allowed[:, :-1].any(1, keepdim=True)
        weights = torch.where(usable, logits[:, :-1], 0.0).softmax(-1)
        write = torch.bmm(weights[:, None], extra[key][pos]).squeeze(1)
        ctx = torch.where(
            usable, rms(0.65 * rms(alpha @ cur) + 0.35 * rms(write)), alpha @ cur
        )
    elif route == "past":
        # One causal query at the current position, one earlier-token mixture.
        a = mass[:, :-1]
        a = a / a.sum(1, keepdim=True)
        summary = (a[:, :, None] * zz[:-1, depth].transpose(0, 1)).sum(1)
        ctx = alpha @ cur
        past = rms(0.55 * past + 0.45 * rms(alpha @ summary))
    else:
        raise ValueError(route)
    w = trace[nr:, 4, None]
    v[nr:] = rms(torch.lerp(past, ctx, w))
    trace[nr:, 1] = pos
    trace[nr:, 3] = depth[alpha.argmax(1)]
    return v, trace


def designs(m):
    pilot = json.loads((OUT / m / "pilot/feedback.json").read_text())
    specs = json.loads((OUT / m / "pilot/plan.json").read_text())
    result = {}
    for lens in LENSES:
        # Choose a prior only by fitting examples. Native directions have identical budgets.
        scores = pilot[lens]
        choices = [k for k in scores if k.startswith(("near_", "fit_"))] + [
            "lookback",
            "recent",
            "central",
        ]
        best = max(choices, key=lambda k: (scores[k][-1], scores[k][-2]))
        base = specs[lens][best]
        cfg = {
            k: dict(kind=k, base=base)
            for k in ["native", "reverse", "peak", "value", "graph", "path", "write"]
        }
        cfg["uniform"] = dict(kind="native", power=0.0, base=base)
        for k in ["native", "value", "write", "graph"]:
            cfg[k + "_coupled"] = dict(kind=k, pool="coupled", base=base)
            cfg[k + "_sample"] = dict(kind=k, resample=True, base=base)
        cfg["previous_values"] = dict(kind="value", pool="past", base=base)
        cfg["direct_write"] = dict(kind="write", pool="write", base=base)
        result[lens] = cfg
    return result


@torch.inference_mode()
def main(m, name):
    plan = designs(m)
    run_fit(m, name, plan, prep(m), native_grid, True)


if __name__ == "__main__":
    main(*sys.argv[1:])

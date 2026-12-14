"""All choices here depend on activations and fixed weights only. Each key is one proposal per layer."""

import math
import torch
import torch.nn.functional as F


# Isolate attention heads, route groups, sparse MLP channels and memory features. The
# intervention scripts test transfer across cities and tasks.


def rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-12).rsqrt()


def dot(a, b):
    return (a * b).mean(-1, keepdim=True)


def bank(data, names, maps):
    # Float32 transport is shared by every method. 'raw' is the model's own decoder basis.
    x = data.float()
    routed = torch.bmm(x, maps.transpose(-1, -2))
    result = {}
    for tag, values in [("raw", x), ("map", routed)]:
        src = dict(zip(names, values.unbind(1)))
        for key, val in src.items():
            result[f"{tag}/only/{key}"] = val
        u = {key: rms(val) for key, val in src.items()}
        state = u["state"]
        n = len(state)
        pos = torch.arange(n, device=x.device)
        lag = pos[:, None] - pos[None, :]
        eye = torch.eye(n, device=x.device)
        causal = lag >= 0
        # A least-squares innovation, removing what the previous trajectory already carried.
        prev = state[(pos - 1).clamp(min=0)]
        vel = rms(state - prev)
        result[f"{tag}/difference/velocity"] = vel
        result[f"{tag}/difference/acceleration"] = vel - vel[(pos - 1).clamp(min=0)]
        result[f"{tag}/difference/orthogonal"] = state - dot(state, prev) * prev
        running = state.cumsum(0) / (pos[:, None] + 1)
        result[f"{tag}/difference/online_center"] = state - running
        result[f"{tag}/difference/self_exclude"] = state - state.mean(0)
        result[f"{tag}/difference/extrapolate"] = 2 * state - prev
        result[f"{tag}/difference/bandpass"] = (
            2 * state - prev - state[(pos + 1).clamp(max=n - 1)]
        )
        # State trajectory whitening and singular-mode rejection.
        gram = state @ state.T / state.size(1)
        e, q = torch.linalg.eigh(gram)
        result[f"{tag}/spectral/whiten"] = (
            (q * (e.clamp_min(0.01).rsqrt())) @ q.T @ state
        )
        result[f"{tag}/spectral/ridge"] = torch.linalg.solve(gram + eye, state)
        for k in [1, 3, 7]:
            result[f"{tag}/spectral/deflate{k}"] = state - q[:, -k:] @ (
                q[:, -k:].T @ state
            )
        for name, v in u.items():
            if name == "state":
                continue
            # A paired cross-component representation; same block here.
            result[f"{tag}/join/{name}"] = 0.5 * (state + v)
        # Structured context models. Each draws from a different part of the block.
        for name in (
            "content",
            "excess",
            "span",
            "respool",
            "memory",
            "supportQ",
            "active128",
            "catch",
            "novel",
            "effect",
            "aligned",
            "peak",
        ):
            v = u[name]
            sim = state @ v.T / state.size(1)

            def put(key, t):
                result[f"{tag}/{key}/{name}"] = t

            put("residualize", state - dot(state, v) * v)
            put("contrast", state - v)
            put("component_first", v + 0.5 * state)
            put("state_first", state + 0.5 * v)
            put("context_delta", state + rms(v - u["self"]))
            # Content-addressed memory: attend over a different layer's source bank.
            cross = sim.masked_fill(eye.bool(), -torch.inf)
            put("retrieve", state + v[cross.argmax(1)])
            put("soft_retrieve", state + rms((cross * math.sqrt(n)).softmax(1) @ v))
            put("opposition", state + v[sim.argmin(1)])
            # Depth recurrence with activation-dependent retention and a write gate.
            # Parallel prefix-scan weights are g_j times the product of later forget gates.
            novelty = (1 - dot(v, v[(pos - 1).clamp(min=0)])).clamp(0, 2)
            g = (novelty / (1 + novelty)).clamp(0.02, 0.98)
            g = g.squeeze(1)
            g[0] = 1
            logf = (1 - g.clamp_max(0.9999)).log().cumsum(0)
            gate = (
                (logf[:, None] - logf[None, :]).clamp_max(0).exp() * g[None, :]
            ) * causal
            mem = rms(gate @ v)
            put("gated", state + mem)
            put("innovation", state + rms(v - mem))
            # Causal depth convolution, then agreement-based backoff to a shorter context.
            kernel = torch.exp(-0.5 * lag.clamp_min(0)) * causal
            smooth = rms(kernel @ v)
            put("ema", state + smooth)
            support = dot(v, smooth).clamp(0, 1)
            put("backoff", state + rms(support * v + (1 - support) * smooth))
            # Orthogonal complement to the dominant context direction.
            put("remove_common", state + rms(v - v.mean(0)))
            put(
                "local_ngram",
                state + rms(v + v[(pos - 1).clamp(min=0)] - v[(pos - 2).clamp(min=0)]),
            )
        for name, l, r in [
            ("transition", "successor", "respool"),
            ("retrieval", "span", "memory"),
            ("gate_shift", "novel", "up"),
            ("writing", "ff", "att"),
            ("specificity", "supportQ", "opposeQ"),
            ("firing", "pos128", "neg128"),
            ("context_mlp", "effect", "peak"),
            ("head_path", "support", "catch"),
        ]:
            result[f"{tag}/couple/{name}"] = state + rms(u[l] + u[r])
            result[f"{tag}/cancel/{name}"] = state + rms(u[l] - u[r])
    return result

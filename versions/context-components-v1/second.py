"""Second wave. The source shortlist is chosen on the fitting split of each model."""

import math
import torch
from candidates import rms, dot


def design(base, sources):
    out = {}
    for basis in ["map", "raw"]:
        x = rms(base[f"{basis}/only/state"])
        y = rms(base[f"{basis}/only/ff"])
        n, d = x.shape
        pos = torch.arange(n, device=x.device)
        dist = pos[:, None] - pos[None, :]
        past = (dist > 0).float()
        ident = torch.eye(n, device=x.device)
        gram = x @ x.T / d
        # Remove directions predictable from the other layers (ridge leave-one-out).
        inverse = torch.linalg.inv(gram + ident)
        err = rms((inverse @ x) / inverse.diagonal()[:, None])
        delta = rms(x - x[(pos - 1).clamp_min(0)])
        endpoint = x[-1:]
        # Extra measurements can be concentrated on the semantically active half of depth.
        tail = pos // 2 + n // 2
        offset = torch.where(pos % 2 == 0, -1, 1)
        near = (tail + offset).clamp(0, n - 1)
        for src in sources:

            def put(code, val):
                out[f"{basis}/{code}/{src}"] = val

            v = rms(base[f"{basis}/only/{src}"])
            # 1. Bind early contextual features to late state trajectories, deterministically.
            put("fold", x[tail] + v)
            put("reverse", x + v.flip(0))
            put("late", x[tail] + v[near])
            put("lag", x + v[(pos - 1).clamp_min(0)])
            put("lead", x + v[(pos + 1).clamp_max(n - 1)])
            # 2. Fast weights. Earlier layers store key -> update associations in a
            # linear memory; the current component queries that memory, not the vocabulary.
            cos = v @ v.T / d
            put("fast", x + rms((cos * past) @ delta))
            put("fast_ff", x + rms((cos * past) @ y))
            put("fast_reverse", x + rms((gram * past) @ v))
            # 3. Ridge regression with one sample per layer. For each held-out layer
            # estimate its component from the other states and isolate the surprise.
            surprise = (inverse @ v) / inverse.diagonal()[:, None]
            put("cross_error", x + rms(surprise))
            put("predicted", x + rms(v - surprise))
            put("state_error", err + v)
            # 4. Prediction by partial matching: repeat the transition that followed
            # a similar contextual pattern. Every transition ends no later than i.
            prev = (pos - 1).clamp_min(0)
            match = (cos + cos[prev][:, prev]).masked_fill(dist < 2, -torch.inf)
            dest = (match.argmax(1) + 1).minimum(pos)
            put("analogy", x + rms(v[dest] - v[(dest - 1).clamp_min(0)]))
            put("continuation", x + v[dest])
            # 5. Information suppressed at the endpoint vs information newly inserted.
            put("suppress", rms(x - dot(x, endpoint) * endpoint) + v)
            put("remove_output", x + rms(v - dot(v, endpoint) * endpoint))
            put("innovation_pair", delta + v)
            put("direction", x + rms(v - dot(v, x) * x))
            put("slow", x + rms(v.cumsum(0)))
            # 6. One-to-one soft alignment of states and components. Balance both
            # margins to avoid routing every state to one dominant component.
            K = ((x @ v.T / d) * math.sqrt(n)).softmax(1)
            for _ in range(5):
                K = K / K.sum(0, keepdim=True).clamp_min(1e-9)
                K = K / K.sum(1, keepdim=True).clamp_min(1e-9)
            put("balanced", x + rms(K @ v))
            put("transport", x + v[K.argmax(1)])
            # 7. Scatter in the space of incoming/outgoing writes, with residual gating.
            active = dot(v, delta).clamp(-1, 1)
            put("predictive_gate", x + (1 - active) * v)
            put("nonlinear", x + rms(v * torch.sigmoid(y)))
            put("fast_delta", x + rms((cos * past) @ (v - v[prev])))
            # 8. Carrier from a different decoder basis, with the same frozen depth.
            other = "raw" if basis == "map" else "map"
            u = rms(base[f"{other}/only/{src}"])
            put("dual", x + u)
            put("dual_fold", x[tail] + u)
        # Across-source covariance: let the available components vote for a
        # contextual direction, or isolate the least redundant component.
        V = torch.stack([rms(base[f"{basis}/only/{s}"]) for s in sources], 1)
        G = V @ V.transpose(1, 2) / d

        def gather(score):
            return V[pos, score.argmax(1)]

        agreements = G.mean(-1)
        for k, a in [
            ("consensus", agreements),
            ("minority", -agreements),
            ("specific_out", dot(V, x[:, None]) - dot(V, endpoint)),
            ("surprise_vote", dot(V, err[:, None])),
            ("contrast_vote", dot(V, y[:, None]) - dot(V, x[:, None])),
        ]:
            a = a.reshape(n, len(sources))
            out[f"{basis}/committee/{k}"] = x + gather(a)
            out[f"{basis}/blend/{k}"] = x + rms(
                (a.mul(6).softmax(1)[:, :, None] * V).sum(1)
            )
    return out

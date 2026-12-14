"""Refine the fitting winner's recency and single-state allocation, keeping one family.
Add a paired sensitivity analysis over transformations of the same 100 readouts.
"""

import sys, json
from competition import run
from proposals import LENSES
from source_data import OUT


def design(m):
    folder = OUT / m / "compete"
    initial = json.loads((folder / "plan.json").read_text())
    scores = json.loads((folder / "feedback.json").read_text())
    result = {}
    for l in LENSES:
        # Prefer a simple grid over graph diffusion when tied.
        viable = [
            k
            for k in scores[l]
            if k.endswith("__coverage_unique") or k.endswith("__unique")
        ]
        allowed = [
            "single",
            "recent",
            "mixture",
            "uniform",
            "late",
            "strata",
            "pair",
            "focus",
            "equal",
        ]
        candidates = [k for k in viable if k.split("__")[0] in allowed]
        pick = min(candidates, key=lambda k: (-scores[l][k][-1], -scores[l][k][-2], k))
        src = initial[l][pick.split("__")[0]]
        mode = src["family"]
        spec = src["config"]
        assert mode in ("grid", "strata")
        configs = {"from_fit": spec}

        def add(name, params):
            updated = spec | params
            if updated not in configs.values():
                configs[name] = updated

        for nr in (7, 16, 31, 63 if m == "qwen" else 26):
            add(f"current{nr}", {"current": nr})
        for v in (1.0, 1.5, 2.0, 3.0, 4.0):
            add(f"recency{v}", {("recent" if mode == "grid" else "exponent"): v})
        for tag, lo, hi in [
            ("broad", 0.05, 0.98),
            ("middle", 0.28, 0.80),
            ("upper", 0.40, 0.98),
            ("late", 0.55, 0.99),
            ("early", 0.08, 0.70),
        ]:
            add(tag, dict(lo=lo, hi=hi) if mode == "grid" else dict(band=[lo, hi]))
        for pct in (0, 25, 50, 75, 100):
            n = pct // 25
            add(
                f"single{pct}",
                dict(shares=[0.0] * n + [0.25, 0.4, 0.55, 0.7][n:])
                if mode == "grid"
                else dict(single=pct / 100),
            )
        if mode == "grid":
            for share in (0.2, 0.35, 0.5, 0.65):
                add("share" + str(share), dict(shares=[0.0, share, share, share]))
            for t in (0.005, 0.02, 0.12, 0.5):
                add(
                    "tau" + str(t),
                    dict(tau=t, route="cosine", shares=[0.0, 0.25, 0.5, 0.65]),
                )
            for weight in (0.0, 0.35, 0.65):
                add("center" + str(weight), dict(center=weight, bg="near"))
        else:
            for mass in (0.0, 0.15, 0.55, 0.8, 1.0):
                add("mix" + str(mass), dict(mix=mass))
            for r in ("native", "cosine", "pair", "any", "graph", "value"):
                add("route" + r, dict(route=r))
        result[l] = {k: dict(family=mode, config=c) for k, c in configs.items()}
    return result


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], design(sys.argv[1]))

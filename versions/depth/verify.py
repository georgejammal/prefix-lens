"""Independently recompute all eight headline conditions with the released scorer."""

from pathlib import Path
import numpy as np
import pandas as pd
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_over_layers

base = Path("outputs/J++-depth-interpolation")
summary = pd.read_csv(base / "scores.csv", keep_default_na=False)
audit = []
for path in sorted((base / "raw").glob("*.npz")):
    with np.load(path) as raw:
        ranks = raw["ranks"]
        positions = raw["points"]
        pairs = raw["pairs"]
    method = path.stem
    m, a, b, k = positions.T
    a, b, k = (x.astype(int) for x in (a, b, k))
    for mode in ("adjacent", "shuffled"):
        s = (m == mode) & (k == 1)
        assert sorted(np.r_[a[s], b[s]]) == sorted([0, 62] + list(range(1, 62)) * 2)
        distances = np.abs(a[s] - b[s])
        valid = (distances == 1) if mode == "adjacent" else (distances > 1)
        assert valid.all()
    for name in (
        "seven",
        "all",
        "adjacent-1",
        "adjacent-2",
        "adjacent-5",
        "shuffled-1",
        "shuffled-2",
        "shuffled-5",
    ):
        r = m == "real"
        if name == "seven":
            r &= np.isin(a, np.arange(8, 57, 8))
        if "-" in name:
            mode, n = name.split("-")
            r |= (m == mode) & np.isin(
                k, {1: (3,), 2: (2, 4), 5: (1, 2, 3, 4, 5)}[int(n)]
            )
        f = pd.DataFrame(
            np.tile(pairs, (int(sum(r)), 1)), columns=["eval", "item", "intermediate"]
        )
        f["rank"] = ranks[r].reshape(-1)
        f["lens"] = method
        score = pass_at_k_over_layers(f, [10]).set_index("eval").pass_at_k.sort_index()
        cmp = (
            summary[
                (summary.lens == method)
                & (summary.scheme == name)
                & (summary.reference == "")
            ]
            .set_index("task")
            .estimate_pp.sort_index()
        )
        assert score.index.tolist() == cmp.index.tolist()
        assert np.allclose(score * 100, cmp, atol=1e-10, rtol=0)
        audit.append((method, name, len(score)))
print(
    "Verified",
    sum(n for _, _, n in audit),
    "task and macro scores against the upstream metric.",
)

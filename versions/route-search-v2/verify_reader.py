"""Independent replay of the portable reader against archived per-prompt predictions."""

from source_data import OUT, COUNT, raw, commit
from experiment import prep
from competition import get_native
from heldout import read
from ranked_reader import read_ranked, read_lookback
from rank_job import token_info
from lexical import vocab
import sys
import numpy as np
import torch


@torch.inference_mode()
def main(m, stage):
    (W, g, mask), maps, _ = prep(m)
    tables = vocab(m, (W, g, mask)), token_info(m, len(W))
    plans = {p: read(m, p, "frozen") for p in ["ranker", "blend"]}
    ix = np.linspace(0, COUNT[m] - 1, 16).round().astype(int)
    checks = []
    for i in ix.tolist():
        x, r = raw(m, False, i)
        e = get_native(m, False, i, r)
        args = (
            x.cuda(),
            W,
            g,
            mask,
            e["layers"],
            e["last"],
            e["write"].float().norm(dim=-1),
            torch.as_tensor(r["ids"], device=W.device),
            tables,
        )
        for l in ["logit", "jpp"]:
            for key, fn, suffix in [
                ("ranker", read_ranked, "form_word"),
                ("blend", read_lookback, "time__full"),
            ]:
                y, trace, n = fn(
                    *args, plans[key][l], maps=maps if l == "jpp" else None
                )
                with np.load(OUT / m / key / "test" / f"{i:03d}.npz") as a:
                    ref = a[l + "__" + suffix]
                hits = lambda ids: [
                    bool(np.isin(ids, v).any()) for v in r["labels"].values()
                ]
                checks.append(
                    dict(
                        model=m,
                        index=i,
                        lens=l,
                        reader=key,
                        budget=n,
                        different_slots=int(np.sum(y != ref)),
                        different_sets=int(np.sum(np.sort(y, 1) != np.sort(ref, 1))),
                        hits_match=hits(y) == hits(ref),
                    )
                )
        print("replay", m, i, flush=True)
    report = dict(
        gpu=torch.cuda.get_device_name(),
        checks=checks,
        slots=sum(q["different_slots"] for q in checks),
        hit_changes=sum(not q["hits_match"] for q in checks),
        count=len(checks),
        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
    )
    commit(OUT / m / stage / "replay.json", report)
    print("DONE", m, report["slots"], report["hit_changes"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

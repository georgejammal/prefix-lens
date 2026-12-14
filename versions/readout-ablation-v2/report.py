import json
import os
import numpy as np
import pandas as pd
from settings import CAPTURE, RESULTS, RUN, COUNT, N, schedules


def save(frame, filename):
    RESULTS.mkdir(exist_ok=True, parents=True)
    target = RESULTS / filename
    tmp = target.with_suffix(f".{os.getpid()}.tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(target)


def records(timings):
    for model, count in COUNT.items():
        cases = json.loads((RUN / f"{model}.json").read_text())
        assert len(cases) == count
        for sch, depths in schedules(N[model]).items():
            for lens in ("jpp", "logit"):
                for case in cases:
                    path = (
                        CAPTURE
                        / "candidates"
                        / model
                        / sch
                        / lens
                        / f"{case['index']:03d}.npz"
                    )
                    with np.load(path, allow_pickle=False) as data:
                        meta = json.loads(data["meta"].item())
                        timings.append(
                            dict(
                                model=model,
                                schedule=sch,
                                lens=lens,
                                uid=case["uid"],
                                task=case["task"],
                                tokens=case["length"],
                                **meta["timing"],
                            )
                        )
                        assert all(meta[k] == v for k, v in case.items())
                        assert meta["layers"] == depths and (
                            meta["model"],
                            meta["lens"],
                            meta["schedule"],
                        ) == (model, lens, sch)
                        age = meta["cutoff_position"] - data["coords"][:, 0]
                        singles, pairs = data["single_ranks"], data["pair_ranks"]
                        for mode in ("current", "near", "far", "prefix"):
                            mask = {
                                "current": age == 0,
                                "near": age <= 4,
                                "far": (age == 0) | (age > 4),
                                "prefix": age >= 0,
                            }[mode]
                            indices = data[mode + "_pairs"]
                            for col, word in enumerate(meta["labels"]):
                                best = None
                                total = 0
                                for k in range(1, 7):
                                    if k == 1:
                                        ranks = singles[mask, col]
                                    elif k == 2:
                                        ranks = pairs[indices, col]
                                    else:
                                        ranks = data[f"{mode}_{col}_{k}_ranks"]
                                    rank = int(ranks.min()) if len(ranks) else None
                                    if rank is not None:
                                        best = (
                                            min(rank, best)
                                            if best is not None
                                            else rank
                                        )
                                    total += len(ranks)
                                    yield dict(
                                        model=model,
                                        lens=lens,
                                        layers=sch,
                                        mode=mode,
                                        arity=k,
                                        uid=case["uid"],
                                        task=case["task"],
                                        item=case["item"],
                                        target=word,
                                        exact_rank=rank,
                                        cumulative_rank=best,
                                        candidates=len(ranks),
                                        cumulative_candidates=total,
                                    )


def main():
    timings = []
    df = pd.DataFrame(records(timings))
    save(pd.DataFrame(timings), "search-timings.csv")
    save(df, "target-stages.csv")
    keys = ["model", "lens", "layers", "mode", "arity"]
    rows = []
    for kind in ("exact_rank", "cumulative_rank"):
        for cutoff in (1, 5, 10, 20):
            hit = df.assign(hit=df[kind].le(cutoff))
            tasks = (
                hit.groupby(keys + ["task", "uid"])
                .hit.mean()
                .groupby(keys + ["task"])
                .mean()
                .reset_index()
            )
            macro = tasks.groupby(keys).hit.mean().reset_index().assign(task="macro")
            rows.append(
                pd.concat([tasks, macro])
                .assign(metric=kind, cutoff=cutoff)
                .rename(columns={"hit": "recall"})
            )
    save(pd.concat(rows, ignore_index=True), "scores.csv")


if __name__ == "__main__":
    main()

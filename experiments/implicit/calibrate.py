"""Fit only on the official seed-0 fitting split and disjoint arithmetic calibration."""

from collections import Counter
import numpy as np
from safetensors.torch import save_file
from engine import (
    Engine,
    SOURCE,
    GEMMA,
    scores,
    read,
    save,
    tok_forms,
    torch,
    staged_dispatch,
)
from versions.residual_binding.fitting import fit
from lens_evals.readout_evals.readout_eval_items import (
    load_readout_eval_items,
    MACRO_EVALS,
    filter_items_by_correctness,
    split_fitting_items,
)
from lens_evals.readout_evals.readout_evals import (
    _item_readout_and_candidates,
    ReadoutEvalRunner,
)


def cohort(e):
    path = e.dest / "split.json"
    if path.exists():
        return read(path)
    runner = ReadoutEvalRunner(e.m, {}, layers=list(range(e.n)), max_seq_len=512)
    items = load_readout_eval_items(slugs=MACRO_EVALS)
    csv = e.dest / "correct.csv"
    if not csv.exists():
        print("GRADING", len(items))
        df = runner.grade_model_correctness(items, hf_model_name=GEMMA)
        df.to_csv(csv.with_suffix(".tmp"), index=False)
        csv.with_suffix(".tmp").replace(csv)
    passed = filter_items_by_correctness(
        items, hf_model_name=GEMMA, correctness_csv=str(csv)
    )
    parts = split_fitting_items(runner.scoreable_items(passed), seed=0)
    result = {}
    for part, rows in zip(["dev", "test"], parts):
        result[part] = []
        for it in rows:
            rec = _item_readout_and_candidates(e.m, it, 512)
            ids = rec.input_ids_Int_1S[0, : rec.readout_position + 1].tolist()
            labels = rec.candidate_ids_by_intermediate
            assert all(set(v) - e.exclude for v in labels.values())
            result[part].append(
                dict(task=it.eval_slug, item=it.name, ids=ids, labels=labels)
            )
        print(part, Counter(x["task"] for x in result[part]))
    result["fit"] = []
    rows = read(SOURCE / "fit.json")
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        cases = []
        for row in (a, b):
            y = tok_forms(e.tok, row["intermediates"][0], True)
            foil = tok_forms(e.tok, row["foil"], True)
            ids = e.encode(row["prompt"])
            if y and foil and not set(y) & set(foil) and not set(y + foil) & set(ids):
                cases.append(
                    dict(
                        ids=ids,
                        item=row["name"],
                        task="arithmetic",
                        labels=dict(y=y, foil=foil),
                    )
                )
        if len(cases) == 2:
            result["fit"].extend(cases)
    train = {tuple(x["ids"]) for x in result["dev"] + result["fit"]}
    assert not any(tuple(x["ids"]) in train for x in result["test"])
    assert not any(
        tuple(e.encode(x["prompt"])) in train for x in read(SOURCE / "official.json")
    )
    save(path, result)
    return result


def greedy(rank, weights, k=64):
    # Every item has equal weight within a task. Count additional hits first.
    hit = (rank <= 10) * weights
    soft = np.minimum(1.0, 10.0 / rank)
    total = hit.sum(1)
    cover = np.zeros(rank.shape[1])
    active = np.ones(rank.shape[0], dtype=bool)
    picks = []
    for _ in range(k):
        gain = hit @ (cover < 1).astype(float)
        best = np.where(active & (gain >= gain[active].max() - 1e-12))[0]
        v = (weights * np.maximum(0, soft[best] - cover)).sum(1)
        best = best[v >= v.max() - 1e-12]
        ix = int(best[total[best].argmax()])
        picks.append(ix)
        cover = np.maximum(cover, soft[ix])
        active[ix] = False
    return picks


@torch.no_grad()
def select(e, cases):
    path = e.dest / "heads.json"
    if path.exists():
        return read(path)
    e.configure([(j, h) for j in range(e.n) for h in range(32)])
    mats = []
    tasks = []
    sizes = []
    for i, c in enumerate(cases):
        targets = [v for v in c["labels"].values() if not set(c["ids"]) & set(v)]
        if not targets:
            continue
        f = e.dest / "fit_ranks" / f"{i:03d}.npy"
        if not f.exists():
            _, h, p, _ = e.extract(c["ids"], select=True)
            ranks = (
                torch.cat(
                    [scores(e.decode(z), targets) for z in ((h + p) / 2).split(128)]
                )
                .cpu()
                .numpy()
            )
            f.parent.mkdir(exist_ok=True)
            with f.with_suffix(".tmp").open("wb") as fp:
                np.save(fp, ranks)
            f.with_suffix(".tmp").replace(f)
            if i % 10 == 0:
                print("HEAD SELECTION", i, len(cases), e.cos)
        mats.append(np.load(f))
        tasks.append(c["task"])
        sizes.append(len(targets))
    n = Counter(tasks)
    wt = np.concatenate(
        [np.full(s, 1.0 / (len(n) * n[t] * s)) for s, t in zip(sizes, tasks)]
    )
    order = [e.order[i] for i in greedy(np.concatenate(mats, 1), wt)]
    save(path, order)
    return order


def run(evaluate=None):
    e = Engine("gemma", training=True)
    with staged_dispatch():
        splits = cohort(e)
        e.configure(select(e, splits["dev"]))
        # A singleton class cannot supply a within-task negative. Keep it only
        # for head ordering and never synthesize negatives from test examples.
        pool = splits["dev"]
        eligible = [
            row
            for row in pool
            if any(
                candidate["task"] == row["task"]
                and set(sum(candidate["labels"].values(), [])).isdisjoint(
                    sum(row["labels"].values(), [])
                )
                for candidate in pool
            )
        ]
        cases = eligible + splits["fit"]
        save(
            e.dest / "calibration_used.json",
            dict(
                head_order=[r["item"] for r in pool],
                binding=[r["item"] for r in cases],
                omitted=[r["item"] for r in pool if r not in eligible],
            ),
        )
        xs = []
        ys = []
        for i, c in enumerate(cases):
            _, h, p, _ = e.extract(c["ids"])
            xs.append(h)
            ys.append(p)
            if i % 20 == 0:
                print("FEATURES", i, len(cases), e.cos)
        reader = fit(
            torch.stack(xs),
            torch.stack(ys),
            cases,
            e.m._lm_head.weight,
            e.m._final_norm.weight.detach().float(),
        )
        assert all(torch.isfinite(x).all() for x in reader.parameters())
        p = e.dest / "reader.safetensors"
        save_file(reader.cpu().state_dict(), str(p.with_suffix(".tmp")))
        p.with_suffix(".tmp").replace(p)
        print("FROZEN", len(cases), e.n)
    if evaluate:
        from suite import run as evaluate_parts

        e.configure(e.order[: e.n])
        e.binding = reader.to(e.device)
        evaluate_parts(e, evaluate)


if __name__ == "__main__":
    run(evaluate=["official", "test", "contrast", "same_test", "extra", "sentence"])

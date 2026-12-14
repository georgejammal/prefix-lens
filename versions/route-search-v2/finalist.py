"""Select algorithms on each model's own fitting split; freeze BEFORE held-out scoring.
Four distinct tracks keep the unchanged top ten, no-repeat rule, semantic reranking
and feedback edits separate. Fitting scores never combine predictions across methods.
"""

import sys, time, json
from collections import defaultdict
import numpy as np
import torch
from heldout import add, record
from source_data import OUT, COUNT, FIT, raw, freeze, commit
from experiment import prep, views, backgrounds
from competition import make_vectors, get_native
from proposals import LENSES, select
from novelty import distinct
import semantic
import feedback


def read(m, stage, name):
    return json.loads((OUT / m / stage / (name + ".json")).read_text())


def candidates(m, include_refine=True):
    choices = {l: defaultdict(list) for l in LENSES}
    for stage in ["pilot", "routing", "strata", "compete", "semantic", "feedback"] + (
        ["refine"] if include_refine else []
    ):
        report = read(m, stage, "feedback")
        plan = read(m, stage, "plan")
        for lens in LENSES:
            for key, curve in report[lens].items():
                label, _, rule = key.partition("__")
                rule = rule or "plain"
                if stage in ("pilot", "routing", "strata"):
                    family = {"pilot": "grid", "routing": "native", "strata": "strata"}[
                        stage
                    ]
                    spec = dict(family=family, config=plan[lens][label])
                elif stage == "semantic":
                    spec = dict(
                        family="semantic",
                        source=plan[lens]["source"],
                        config=plan[lens]["policies"][label],
                    )
                elif stage == "feedback":
                    spec = dict(
                        family="feedback",
                        source=plan[lens]["source"],
                        config=plan[lens]["policies"][label],
                    )
                else:
                    spec = plan[lens][label]
                if spec["family"] == "cycle":
                    continue
                track = "conditional" if "unique" in rule else "strict"
                if stage == "semantic":
                    track = "semantic_" + track
                if stage == "feedback":
                    track = "feedback"
                choices[lens][track].append(
                    dict(stage=stage, key=key, spec=spec, rule=rule, curve=curve)
                )
    return choices


def choose(m, include_refine=True):
    choices = candidates(m, include_refine)

    def priority(c):
        # Favor the simpler policy in an exact tie at the two largest budgets.
        return (
            -c["curve"][-1],
            -c["curve"][-2],
            len(json.dumps(c["spec"])),
            c["stage"],
            c["key"],
        )

    return {
        l: {k: min(rows, key=priority) for k, rows in v.items()}
        for l, v in choices.items()
    }


def semantic_candidate(data, config, rule):
    ids = semantic.refine(data, config).cpu().numpy()
    if rule == "both":
        merged = np.concatenate([data["ids"][:, :10].cpu().numpy(), ids[7:, :10]])
        keep = select(merged)
        return merged[keep], keep, 200
    if rule == "plain":
        out = ids[:, :10]
    elif rule == "unique":
        out = distinct(ids, ids)
    else:
        raise ValueError(rule)
    cost = 200 if config["kind"] in ("visible", "clues", "topic", "neighbors") else 100
    return out, np.arange(100), cost


def generate(z, bg, e, maps, lens, plan, decoder, visible):
    records = {}
    semantics = {}
    for name, row in plan.items():
        spec = row["spec"]
        family = spec["family"]
        rule = row["rule"]
        if family == "semantic":
            source = json.dumps(spec["source"], sort_keys=True)
            if source not in semantics:
                v, trace = make_vectors(z, bg, e, maps, lens, spec["source"])
                semantics[source] = semantic.initialize(
                    v[:100], trace[:100], decoder, visible
                )
            data = semantics[source]
            ids, ix, budget = semantic_candidate(data, spec["config"], rule)
            trace = data["trace"]
        elif family == "feedback":
            v, trace = make_vectors(z, bg, e, maps, lens, spec["source"])
            ids, ix = feedback.predict(
                v, decoder, spec["config"], torch.as_tensor(visible, device=z.device)
            )
            budget = spec["config"].get("n", 100)
            trace = trace[:budget]
        else:
            v, trace = make_vectors(z, bg, e, maps, lens, spec)
            budget = 100 if rule in ("fixed", "unique") else 200
            trace = trace[:budget]
            out = record(v[:budget], decoder, family)
            ids = out[rule]
            ix = out[rule + "ix"] if rule + "ix" in out else np.arange(len(ids))
            if "unique" in rule:
                records[name + "__rank"] = out[rule + "rank"]
        assert ids.shape == (100, 10) and 100 <= budget <= 200
        assert not any((ix < 0) | (ix >= budget))
        records[name + "__output"] = ids
        records[name + "__selection"] = np.asarray(ix, dtype=np.int16)
        records[name + "__budget"] = budget
        records[name + "__trace"] = trace.cpu().numpy()
    return records


@torch.inference_mode()
def main(m, stage):
    folder = OUT / m / stage
    plan = choose(m)
    sig = freeze(folder / "frozen.json", plan)
    print("LOCKED", m, stage, sig, flush=True)
    decoder, maps, bank = prep(m)
    start = time.time()
    for fit in (True, False):
        if fit:
            checks = {l: {k: defaultdict(list) for k in plan[l]} for l in LENSES}
        for i in range(FIT[m] if fit else COUNT[m]):
            dest = folder / ("fit-replay" if fit else "test") / f"{i:03d}.npz"
            if dest.exists() and not fit:
                with np.load(dest) as f:
                    assert str(f["signature"]) == sig
                continue
            x, r = raw(m, fit, i)
            e = get_native(m, fit, i, r)
            archive = dict(
                index=i, task=r["task"], item=r["item"], tokens=r["ids"], signature=sig
            )
            for lens, z in views(x, maps).items():
                bg = backgrounds(z, bank[lens], i if fit else None)
                pred = generate(z, bg, e, maps, lens, plan[lens], decoder, r["ids"])
                if fit:
                    for k in plan[lens]:
                        ids = pred[k + "__output"]
                        checks[lens][k][r["task"]].append(
                            np.mean(
                                [
                                    [
                                        np.isin(ids[:n], forms).any()
                                        for n in (7, 20, 50, 100)
                                    ]
                                    for forms in r["labels"].values()
                                ],
                                0,
                            )
                        )
                else:
                    add(archive, lens, pred)
            if not fit:
                commit(dest, archive)
            if i % 25 == 0:
                print(
                    "replay" if fit else "test",
                    i,
                    round(time.time() - start, 1),
                    flush=True,
                )
        if fit:
            verified = {}
            for l, stats in checks.items():
                for k, bytask in stats.items():
                    curve = 100 * np.mean([np.mean(a, 0) for a in bytask.values()], 0)
                    verified[l + "__" + k] = curve.tolist()
                    np.testing.assert_allclose(
                        curve,
                        plan[l][k]["curve"],
                        rtol=1e-6,
                        atol=1e-4,
                        err_msg=l + " " + k,
                    )
            commit(folder / "verified.json", verified)
            print("All fitting curves reproduced.", flush=True)
    commit(
        folder / "complete.json",
        dict(
            signature=sig,
            count=COUNT[m],
            gpu=torch.cuda.get_device_name(),
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        ),
    )
    print("DONE", m, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Post-hoc checks with stored ranks only. No new readouts or fitting."""

import csv, json, math, sys
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

here = Path(__file__).resolve().parent
out = here.parents[1] / "outputs" / here.name
cases = json.loads((here / "cases.json").read_text())


def hit_rate(n, h, b):
    # Exact probability that at least one of h hits is included in b uniform
    # draws without replacement from n layer-position pairs.
    if not h:
        return 0.0
    if b > n - h:
        return 1.0
    return -math.expm1(math.fsum(math.log1p(-b / (n - i)) for i in range(h)))


for model in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(here / "raw" / model)
    rows = []
    for f in sorted((out / model / "ranks").glob("*.npz")):
        i = int(f.stem)
        case = cases[i]
        prompt = tok.apply_chat_template(
            [dict(role="user", content=case["text"])],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        spans = {}
        for k in ("needle", "question"):
            assert prompt.count(case[k]) == 1
            a = prompt.index(case[k])
            b = a + len(case[k])
            spans[k] = np.asarray([x < b and y > a for x, y in enc.offset_mapping])
        with np.load(f) as z:
            assert z["ids"].tolist() == enc.input_ids
            single = z["single"]
            pairs = z["pair"]
            pos = single.shape[1] - 1 - z["coords"][:, 2]
            spans["other"] = ~(spans["question"] | spans["needle"])

            def record(method, subset, budget, values, expected=False):
                rec = dict(
                    index=i, model=model, method=method, subset=subset, readouts=budget
                )
                for col, word in enumerate(("target", "decoy")):
                    hits = int((values[..., col] <= 10).sum())
                    rec[word] = (
                        hit_rate(values.size // 2, hits, budget)
                        if expected
                        else int(hits > 0)
                    )
                rows.append(rec)

            extra = out / model / "extra-ranks" / f.name
            if extra.exists():
                from budgets import extended, BUDGETS

                new = json.loads(
                    (out / model / "extended" / (f.stem + ".json")).read_text()
                )
                n = single.shape[0]
                blocks = list(range(3, 63, 4)) if model == "qwen" else list(range(31))
                xyz = extended(n, blocks, len(enc.input_ids), i)
                with np.load(extra) as v:
                    assert str(v["signature"]) == new["signature"] and np.array_equal(
                        v["coords"], xyz[3000:]
                    )
                    assert np.array_equal(z["coords"], xyz[:3000])
                    pairs = np.vstack([pairs, v["pair"]])
                assert pairs.shape == (70000, 2)
                pos = single.shape[1] - 1 - xyz[:, 2]
                for b in BUDGETS:
                    assert pairs[:b].min(0).tolist() == new["scores"][f"prefix_{b}"]
            budgets = [1000, 2000, 3000] + list(range(10000, len(pairs) + 1, 10000))
            for name, vals in [("seven", single[z["anchors"]]), ("all", single)]:
                for subset, mask in spans.items():
                    v = vals[:, mask]
                    record(name, subset, v.size // 2, v)
                for b in budgets:
                    if b > vals.size // 2:
                        continue
                    record(name, "random_expected", b, vals, True)
            for b in budgets:
                for subset, mask in spans.items():
                    v = pairs[:b][mask[pos[:b]]]
                    record("pairs_" + str(b), subset, len(v), v)
    assert len(rows) in (2100, 4500, 4900)
    summary = []
    for name, subset in dict.fromkeys((r["method"], r["subset"]) for r in rows):
        for budget in (
            sorted(
                {
                    r["readouts"]
                    for r in rows
                    if r["method"] == name and r["subset"] == subset
                }
            )
            if subset == "random_expected"
            else (None,)
        ):
            trials = [
                r
                for r in rows
                if r["method"] == name
                and r["subset"] == subset
                and (not budget or r["readouts"] == budget)
            ]
            assert len(trials) == 100
            t, d = [sum(r[k] for r in trials) for k in ("target", "decoy")]
            summary.append(
                dict(
                    model=model,
                    method=name,
                    subset=subset,
                    n=len(trials),
                    mean_readouts=round(sum(r["readouts"] for r in trials) / 100, 2),
                    target10_pct=round(t, 2),
                    decoy10_pct=round(d, 2),
                    gap10_pp=round(t - d, 2),
                )
            )
    with (out / (model + "-diagnostics.csv")).open("w") as file:
        w = csv.DictWriter(file, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)

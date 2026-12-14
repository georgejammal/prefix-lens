"""Rebuild every score from stored ranks. Count hits at the actual fact/question."""

import csv, json, statistics, sys
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from lens_evals.eval_utils import candidate_token_ids
from reader import sample

here = Path(__file__).resolve().parent
out = here.parents[1] / "outputs" / here.name
cases = json.loads((here / "cases.json").read_text())
for model in sys.argv[1:]:
    tok = AutoTokenizer.from_pretrained(here / "raw" / model)
    n = 63 if model == "qwen" else 31
    anchors = list(range((n + 1) // 8, n, (n + 1) // 8))
    blocks = list(range(3, 63, 4)) if model == "qwen" else list(range(31))
    records = []
    for f in sorted((out / model / "ranks").glob("*.npz")):
        with np.load(f) as z:
            i = int(f.stem)
            case = cases[i]
            s = json.loads((out / model / "scores" / (f.stem + ".json")).read_text())
            prompt = tok.apply_chat_template(
                [dict(role="user", content=case["text"])],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            encoded = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
            assert z["ids"].tolist() == encoded.input_ids and s["sign"] == str(
                z["sign"]
            )
            for w in (case["target"], case["decoy"]):
                assert set(candidate_token_ids(tok, w)).isdisjoint(encoded.input_ids)
            T = len(encoded.input_ids)
            single = z["single"]
            pairs = z["pair"]
            xyz = z["coords"].astype(int)
            assert np.array_equal(xyz, sample(n, blocks, T, i, budget=3007))
            assert single.shape == (n, T, 2) and pairs.shape == (3000, 2)
            arms = {
                "seven_current": single[anchors, -1],
                "all_current": single[:, -1],
                "seven_prefix": single[anchors],
                "all_prefix": single,
            }
            arms.update({f"prefix_{b}": pairs[:b] for b in (1000, 2000, 3000)})
            for key, a in arms.items():
                assert a.reshape(-1, 2).min(0).tolist() == s["scores"][key]
            spans = {}
            for k in ("needle", "question"):
                a = prompt.index(case[k])
                b = a + len(case[k])
                spans[k] = np.asarray(
                    [x < b and y > a for x, y in encoded.offset_mapping]
                )
                assert spans[k].any()
            lags = T - 1 - xyz[:, 2]
            assert np.all(lags >= 0) and np.all(lags < T - 1)
            rec = dict(
                index=i,
                target=case["target"],
                book=case["book"],
                depth=case["depth"],
                length=T,
            )
            for name, span in spans.items():
                rec[name + "_tokens"] = int(sum(span))
                rec[name + "_single_hit"] = int(single[:, span, 0].min() <= 10)
                for k in [1000, 2000, 3000]:
                    subset = span[lags[:k]]
                    rec[f"{name}_samples_{k}"] = int(sum(subset))
                    rec[f"{name}_hit_{k}"] = int(
                        subset.any() and pairs[:k, 0][subset].min() <= 10
                    )
            rec["outside_single_hit"] = int(
                single[:, ~(spans["needle"] | spans["question"]), 0].min() <= 10
            )
            records.append(rec)
    if records:
        with (out / (model + "-audit.csv")).open("w") as file:
            w = csv.DictWriter(file, fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(records)
        print(
            model,
            len(records),
            {k: sum(r[k] for r in records) for k in records[0] if "hit" in k},
        )

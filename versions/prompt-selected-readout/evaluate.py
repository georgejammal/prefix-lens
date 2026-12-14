"""Score the saved top-20 lists without refitting or modifying any choices."""

import json
import re
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from lens_evals.eval_utils import candidate_token_ids

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "outputs/Prompt-selected-Qwen"
NAMES = {
    "prompt_pair": "Prompt-selected pair",
    "prompt_layer": "Prompt-selected layer",
    "fixed_pair": "Fixed pair",
    "fixed_layer": "Fixed layer",
    "smoothed_fixed_pair": "Fixed pair, smoothed fit",
    "smoothed_fixed_layer": "Fixed layer, smoothed fit",
}


def evaluate():
    prediction_bytes = (DEST / "predictions.json").read_bytes()
    selection_bytes = (DEST / "choices.json").read_bytes()
    visible_bytes = (DEST / "visible-prompts.json").read_bytes()
    pred = json.loads(prediction_bytes)
    selected = json.loads(selection_bytes)
    assert pred["selection_sha256"] == sha256(selection_bytes).hexdigest()
    assert (
        pred["visible_sha256"]
        == selected["visible_sha256"]
        == sha256(visible_bytes).hexdigest()
    )
    preds = pred["top20"]
    assert set(preds) == set(selected["choices"]) and len(preds) == 389
    refs = json.loads((DEST / "reference-labels.json").read_text())
    visible = json.loads(visible_bytes)
    tok = AutoTokenizer.from_pretrained(ROOT / "work/q27tok", local_files_only=True)
    rows = []
    for cohort in ("fresh", "released"):
        texts = {r["uid"]: r["text"] for r in visible[cohort]}
        for row in refs[cohort]:
            uid = row["uid"]
            assert set(preds[uid]) == set(NAMES)
            for w in row["intermediates"]:
                ids = set(candidate_token_ids(tok, w))
                if not ids:
                    continue
                info = {
                    "cohort": cohort,
                    "uid": uid,
                    "task": row["task"],
                    "item": row["item"],
                    "intermediate": w,
                    "quoted_in_prefix": bool(
                        re.search(
                            r"(?<!\w)" + re.escape(w) + r"(?!\w)", texts[uid], re.I
                        )
                    ),
                }
                for name, top in preds[uid].items():
                    assert len(top) == len(set(top)) == 20
                    info[name] = next((i for i, t in enumerate(top, 1) if t in ids), 21)
                rows.append(info)
    ranks = pd.DataFrame(rows)
    assert (
        len(ranks.query("cohort=='fresh'")) == 96
        and len(ranks.query("cohort=='released'")) == 526
    )
    assert not ranks.query("cohort=='fresh'").quoted_in_prefix.any()
    assert not ranks.duplicated(["uid", "intermediate"]).any()
    ranks.to_csv(DEST / "target-ranks.csv", index=False)
    scores = []
    paired = []
    comparisons = [
        ("prompt_layer", "prompt_pair"),
        ("fixed_pair", "prompt_pair"),
        ("fixed_layer", "prompt_pair"),
        ("smoothed_fixed_pair", "prompt_pair"),
        ("smoothed_fixed_layer", "prompt_layer"),
        ("fixed_layer", "fixed_pair"),
    ]
    for cohort, sub in ranks.groupby("cohort"):
        order = sorted(sub.task.unique())
        rng = np.random.default_rng(0)
        resamples = {}
        for task in order:
            n = sub[sub.task == task].uid.nunique()
            resamples[task] = rng.multinomial(n, [1 / n] * n, size=20000) / n
        for k in [5, 10, 20]:
            hits = sub.set_index(["task", "uid", "intermediate"])[list(NAMES)].le(k)
            prompts = hits.groupby(level=["task", "uid"]).mean()
            means = prompts.groupby(level="task").mean()
            means.loc["macro"] = means.mean()
            for task, count in means.iterrows():
                part = hits if task == "macro" else hits.loc[task]
                for method, value in count.items():
                    scores.append(
                        {
                            "cohort": cohort,
                            "task": task,
                            "cutoff": k,
                            "method": method,
                            "recall_pct": value * 100,
                            "hits": int(part[method].sum()),
                            "targets": len(part),
                        }
                    )
            for before, after in comparisons:
                delta = prompts[after] - prompts[before]
                draws = (
                    np.mean(
                        [resamples[t] @ delta.loc[t].to_numpy() for t in order], axis=0
                    )
                    * 100
                )
                lo, hi = np.quantile(draws, [0.025, 0.975])
                paired.append(
                    {
                        "cohort": cohort,
                        "cutoff": k,
                        "before": before,
                        "after": after,
                        "difference_pp": 100
                        * (means.loc["macro", after] - means.loc["macro", before]),
                        "lo": lo,
                        "hi": hi,
                        "gained": int((hits[after] & ~hits[before]).sum()),
                        "lost": int((hits[before] & ~hits[after]).sum()),
                    }
                )
    scores = pd.DataFrame(scores)
    paired = pd.DataFrame(paired)
    scores.to_csv(DEST / "scores.csv", index=False)
    paired.to_csv(DEST / "paired.csv", index=False)
    macro = (
        scores[scores.task == "macro"]
        .set_index(["cohort", "method", "cutoff"])
        .sort_index()
    )
    primary = paired.query(
        "cutoff==10 and before=='prompt_layer' and after=='prompt_pair'"
    ).set_index("cohort")
    lines = [
        "# Choosing one Qwen J++ readout from the prompt",
        "The selector learned from 80 official fitting prompts. It committed one layer pair and weight per item on both test cohorts before decoding. Each method then produced one top-20 token list per item. The choice file and prediction file have SHA-256 hashes below.",
        "## Macro recall",
        "| Cohort | One-list method | Recall@5 | Recall@10 | Recall@20 | Top-10 targets |\n|---|---|---:|---:|---:|---:|",
    ]
    for cohort in ("fresh", "released"):
        for method in NAMES:
            s = macro.loc[(cohort, method)]
            vals = [f"{s.at[k, 'recall_pct']:.2f}%" for k in (5, 10, 20)]
            lines[-1] += (
                "\n| "
                + " | ".join(
                    [
                        cohort,
                        NAMES[method],
                        *vals,
                        f"{s.at[10, 'hits']}/{s.at[10, 'targets']}",
                    ]
                )
                + " |"
            )
    lines.extend(
        [
            "## Primary paired comparison at recall@10",
            "| Cohort | Pair minus prompt-selected layer (pp) | Paired 95% interval (pp) | Gained targets | Lost targets |\n|---|---:|---|---:|---:|",
        ]
    )
    for cohort, v in primary.iterrows():
        lines[-1] += (
            f"\n| {cohort} | {v.difference_pp:+.2f} | [{v.lo:+.2f}, {v.hi:+.2f}] | {int(v.gained)} | {int(v.lost)} |"
        )
    lines.extend(
        [
            "## Task breakdown at recall@10",
            "| Cohort | Task | Fixed layer | Prompt-selected layer | Fixed pair | Prompt-selected pair |\n|---|---|---:|---:|---:|---:|",
        ]
    )
    for (cohort, task), s in scores.query("cutoff==10 and task!='macro'").groupby(
        ["cohort", "task"]
    ):
        vals = s.set_index("method").recall_pct
        lines[-1] += (
            "\n| "
            + " | ".join(
                [
                    cohort,
                    task,
                    *[
                        f"{vals[m]:.2f}%"
                        for m in (
                            "fixed_layer",
                            "prompt_layer",
                            "fixed_pair",
                            "prompt_pair",
                        )
                    ],
                ]
            )
            + " |"
        )
    fixed_example = next(iter(selected["choices"].values()))
    a, b, num = fixed_example["fixed_pair"]
    lines.extend(
        [
            "## Interpretation and scope",
            "The primary cohort contains 60 newly written prompts (12 per task, 96 targets) whose visible prefixes are distinct from the release. Every fresh target was tokenizable, eligible under the vocabulary filter and absent as a whole word from its visible prompt. All 60 were kept regardless of the model’s answer. The official cohort contains the established 329 held-out prompts and 526 targets, including the release’s correctness filtering. Each macro equally weights tasks after averaging targets within prompt and prompts within task.",
            "Bootstrap intervals pair the same prompts across methods, condition on the fitted selector, and resample within task (20,000 draws). The fresh set is a small, investigator-written benchmark in familiar task formats. The previous 79.39% recall@10 on the official prompts allowed the evaluator to take the best position separately for each target across 18,973 readouts. The present comparison uses a single list chosen from visible prompt text.",
            "## Frozen choices and predictions",
            f"The fixed layer was {fixed_example['fixed_layer'][0]}. The fixed pair used layers {a} and {b} with weight {num}/11 on the higher layer. The fresh selector used {len(set(tuple(selected['choices'][r['uid']]['prompt_pair']) for r in refs['fresh']))} distinct pair-and-weight choices across 60 prompts.",
            f"Choices SHA-256 `{pred['selection_sha256']}`. Predictions SHA-256 `{sha256(prediction_bytes).hexdigest()}`.",
            "[Protocol](protocol.md) · [Per-task scores](scores.csv) · [Paired comparisons](paired.csv) · [Per-target ranks](target-ranks.csv) · [Frozen choices](choices.json) · [Predicted token IDs](predictions.json) · [Visible prompt text](visible-prompts.json) · [Reference labels](reference-labels.json) · [Calibration data](calibration) · [Selector code](../../work/prompt-selected-readout/select_positions.py) · [Scoring code](../../work/prompt-selected-readout/evaluate.py)",
        ]
    )
    (DEST / "results.md").write_text("\n\n".join(lines) + "\n")
    print(
        scores.query("task=='macro'")
        .pivot(index=["cohort", "method"], columns="cutoff", values="recall_pct")
        .round(2)
    )
    print(
        paired.query("cutoff==10 and after=='prompt_pair'")
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    evaluate()

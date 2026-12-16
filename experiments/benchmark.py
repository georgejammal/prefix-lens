"""Rebuild the matched three-model benchmark from a complete CPU replay.

Only the native BF16 runs contribute to these files. No training or model download.
Run with the replay's outputs directory and a separate empty destination.
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = {"olmo": 31, "qwen": 63, "gemma": 59}
TASKS = ("multihop", "multilingual", "typo", "association", "poetry")
READERS = {"J++": "J++", "Prefix": "Prefix Lens"}


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False) + "\n")


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def cases(directory):
    return [read(p) for p in sorted(directory.glob("*.json"))]


def verify_fit(model, settings):
    """The collector hashed the P, Q, U tensors in module order, not file order."""
    buf = (ROOT / "weights" / f"{model}.safetensors").read_bytes()
    end = 8 + int.from_bytes(buf[:8], "little")
    header = json.loads(buf[8:end])
    h = hashlib.sha256()
    for layer in ("left", "right", "out"):
        a, b = header[layer + ".weight"]["data_offsets"]
        h.update(buf[end + a : end + b])
    if h.hexdigest() != settings["weights"]:
        raise ValueError(f"Checkpoint does not match the {model} evaluation")
    if len(settings["heads"]) != BUDGETS[model] or settings["applied_template"]:
        raise ValueError(f"Unexpected configuration for {model}")


def gemma_calibration(native, heads, dest):
    usage = read(native / "calibration_used.json")
    split = read(native / "split.json")
    dev = [c for c in split["dev"] if c["item"] not in usage["omitted"]]
    fit = dev + split["fit"]
    assert [c["item"] for c in fit] == usage["binding"]
    order = read(native / "heads.json")
    assert order[: len(heads)] == heads
    save(dest / "calibration.json", dict(cases=fit, extra_heads=order[len(heads) :]))
    weights = (ROOT / "weights/gemma.safetensors").read_bytes()
    save(
        dest.parents[1] / "weights/gemma.json",
        dict(
            model="gemma",
            projections=len(heads),
            rank=96,
            width=5376,
            sha256=hashlib.sha256(weights).hexdigest(),
            development=len(dev),
            arithmetic=len(split["fit"]),
            head_selection=len(split["dev"]),
        ),
    )


def benchmark(model, audit, inputs, results):
    """Freeze the exact visible prefix for each eligible prompt and save best ranks."""
    excluded = {
        (x["task"], x["item"])
        for x in read(audit / f"{model}-inputs.json")
        if x["excluded"]
    }
    budget = BUDGETS[model]
    prompts, ranks = [], []
    scores = {key: defaultdict(list) for key in READERS}
    for task in TASKS:
        for chunk in sorted((audit / model).glob(f"{task}.*.json")):
            for row in read(chunk):
                rec = row["trim"]
                if (task, row["item"]) in excluded or not row["labels"]:
                    continue
                if row["target"] is not None and not rec["grade"]:
                    continue
                ids = rec["ids"][: rec["position"] + 1]
                i = len(prompts)
                prompts.append(
                    dict(
                        index=i,
                        task=task,
                        item=row["item"],
                        ids=ids,
                        labels=row["labels"],
                    )
                )
                best = {}
                for key in READERS:
                    groups = rec["ranks"][key]
                    assert len(groups) == len(row["labels"])
                    assert all(len(r) == budget and min(r) >= 1 for r in groups)
                    best[key] = [min(r) for r in groups]
                    scores[key][task].append(mean(int(v <= 10) for v in best[key]))
                for j, (label, forms) in enumerate(row["labels"].items()):
                    ranks.append(
                        dict(
                            index=i,
                            task=task,
                            item=row["item"],
                            target=label,
                            no_visible_id=set(forms).isdisjoint(ids),
                            jpp_rank=best["J++"][j],
                            prefix_lens_rank=best["Prefix"][j],
                        )
                    )
    save(inputs / "test.json", prompts)
    table(results / model / "target_ranks.csv", ranks)
    # Resample prompts within each task. Both readers keep the same draws.
    rng = np.random.default_rng(42)
    draws = np.zeros(10_000)
    for task in TASKS:
        diff = np.array(scores["Prefix"][task]) - scores["J++"][task]
        draws += (
            rng.choice(diff, size=(len(draws), len(diff))).mean(axis=1)
            * 100
            / len(TASKS)
        )
    interval = np.quantile(draws, [0.025, 0.975])
    print(model, len(prompts), len(ranks), {t: len(scores["Prefix"][t]) for t in TASKS})
    for key, reader in READERS.items():
        rates = {t: 100 * mean(scores[key][t]) for t in TASKS}
        macro = mean(rates.values())
        baseline = mean(100 * mean(s) for s in scores["J++"].values())
        low, high = interval if key == "Prefix" else ("", "")
        yield dict(
            model=model,
            projections=budget,
            reader=reader,
            prompts=len(prompts),
            targets=len(ranks),
            **rates,
            macro=macro,
            gain_pp=macro - baseline,
            paired_low_pp=low,
            paired_high_pp=high,
        )


def controls(model, native, inputs, results):
    """Keep alternative ranks missing when the foil has no accepted token."""
    records = []
    for split in ("official", "contrast", "same_test"):
        rows = cases(native / split)
        save(inputs / (split + ".json"), [row["case"] for row in rows])
        target, foil = ("accepted", "alt") if split == "official" else ("y", "foil")
        for key, reader in READERS.items():
            grouped = defaultdict(list)
            for row in rows:
                c = row["case"]
                ranks = {
                    label: min(rr)
                    for label, rr in zip(
                        row["labels"], row["methods"][key], strict=True
                    )
                }
                a, b = ranks[target], ranks.get(foil)
                records.append(
                    dict(
                        reader=reader,
                        group=split,
                        task=c["task"],
                        item=c["item"],
                        target=c["gold"],
                        foil=c["foil"],
                        answer=c["answer"],
                        target_rank=a,
                        foil_rank=b,
                        win10=int(a <= 10 and a <= b) if b else None,
                    )
                )
                grouped[c["task"]].append((a, b))
            for task, rows_ab in grouped.items():
                match = [(a, b) for a, b in rows_ab if b]
                wins = [a <= 10 and a <= b for a, b in match]
                strict = [a <= 10 and a < b for a, b in match]
                paired = split != "official"

                def both(flags):
                    return (
                        sum(
                            a and b
                            for a, b in zip(flags[::2], flags[1::2], strict=True)
                        )
                        if paired
                        else None
                    )

                yield dict(
                    model=model,
                    projections=BUDGETS[model],
                    reader=reader,
                    split=split,
                    task=task,
                    total=len(rows_ab),
                    hit=sum(a <= 10 for a, _ in rows_ab),
                    both_scorable=len(match),
                    win10=sum(wins),
                    strict_win10=sum(strict),
                    tie10=sum(wins) - sum(strict),
                    pairs=len(match) // 2 if paired else None,
                    switched_in10=both(wins),
                    strict_switched_in10=both(strict),
                )
    table(results / model / "control_ranks.csv", records)


def export(source, dest):
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError("Choose an empty output directory")
    audit = source / "format-audit-v1"
    results = dest / "results"
    recall, contrast = [], []
    for model in BUDGETS:
        native = source / "implicit-v1" / model
        inputs = dest / "benchmark" / model
        settings = read(audit / model / "settings.json")
        verify_fit(model, settings)
        save(inputs / "heads.json", settings["heads"])
        if model == "gemma":
            gemma_calibration(native, settings["heads"], inputs)
        recall.extend(benchmark(model, audit, inputs, results))
        contrast.extend(controls(model, native, inputs, results))
    table(results / "recall.csv", recall)
    table(results / "controls.csv", contrast)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    export(args.source, args.out)

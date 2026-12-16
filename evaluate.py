"""Evaluate the single matched-budget Prefix Lens reader on frozen prompts."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

from prefix_lens import MODELS, data, dispatch, load, masks_for


def best_rank(scores, accepted):
    """Find the best rank of any accepted form, with ties sharing the same rank."""
    best = scores[:, accepted].amax(1)
    if not torch.isfinite(best).all():
        raise ValueError("Every accepted form was masked or a readout was invalid")
    return int(1 + (scores > best[:, None]).sum(dim=1).min())


def summarize(records):
    if "ranks" in records[0]:
        tasks = defaultdict(list)
        for row in records:
            tasks[row["task"]].append(mean(x <= 10 for x in row["ranks"].values()))
        recall = {task: 100 * mean(scores) for task, scores in tasks.items()}
        return {"macro": mean(recall.values()), "by_task": recall}

    results = {}
    for task in sorted({r["task"] for r in records}):
        group = [r for r in records if r["task"] == task]
        matched = [r for r in group if r["foil_rank"] is not None]
        wins = [
            r["target_rank"] <= 10 and r["target_rank"] <= r["foil_rank"]
            for r in matched
        ]
        strict = [
            r["target_rank"] <= 10 and r["target_rank"] < r["foil_rank"]
            for r in matched
        ]
        counts = dict(
            prompts=len(group),
            hits=sum(r["target_rank"] <= 10 for r in group),
            comparable=len(matched),
            wins=sum(wins),
            ties=sum(wins) - sum(strict),
            strict_wins=sum(strict),
        )
        if group[0]["split"] != "official":
            # The paired control data reverse the intermediate in adjacent rows.
            for a, b in zip(group[::2], group[1::2], strict=True):
                if (a["target"], a["foil"]) != (b["foil"], b["target"]):
                    raise ValueError("Unexpected order in paired controls")
            if len(matched) != len(group):
                raise ValueError("Incomplete paired controls")
            counts["pairs"] = len(group) // 2
            counts["pair_wins"] = sum(
                a and b for a, b in zip(wins[::2], wins[1::2], strict=True)
            )
            counts["strict_pair_wins"] = sum(
                a and b for a, b in zip(strict[::2], strict[1::2], strict=True)
            )
        results[task] = counts
    return results


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=MODELS)
    cli.add_argument(
        "--split", choices=("test", "official", "contrast", "same_test"), default="test"
    )
    cli.add_argument("--checkpoint", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    torch.set_float32_matmul_precision("highest")
    reader = load(args.model, args.checkpoint)
    model = reader.features.model
    masks = {
        name: torch.tensor(ids, dtype=torch.long, device=model._lm_head.weight.device)
        for name, ids in masks_for(args.model, model).items()
    }
    rows = []
    with dispatch(model):
        for case in data(args.model, args.split):
            ids = torch.tensor([case["ids"]], device=model.input_device)
            mask = masks["arithmetic" if case["task"] == "arithmetic" else "general"]
            scores, _ = reader.read(ids, mask)
            # A single fixed bank serves every label. Only grading sees the targets.
            labels = case["labels"]
            record = dict(item=case["item"], task=case["task"], split=args.split)
            if args.split == "test":
                record["ranks"] = {
                    name: best_rank(scores, forms) for name, forms in labels.items()
                }
            else:
                y, foil = (
                    ("accepted", "alt") if args.split == "official" else ("y", "foil")
                )
                record.update(
                    target=case["gold"],
                    foil=case["foil"],
                    target_rank=best_rank(scores, labels[y]),
                    foil_rank=best_rank(scores, labels[foil])
                    if foil in labels
                    else None,
                )
            rows.append(record)
            del scores
    summary = dict(
        model=args.model,
        split=args.split,
        projections=reader.projections,
        results=summarize(rows),
    )
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(summary, records=rows), indent=2) + "\n")


if __name__ == "__main__":
    main()

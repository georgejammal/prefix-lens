"""Learn sparse layer/position mixtures from fit labels; produce independent single lists."""

from collections import Counter
import json
import numpy as np
import torch
from depth_common import make_decoder
from prepare import ROOT, DATA, RUN, OUT
from select_positions import text_weights

NEG = 160
KS = (1, 2, 3, 4, 6, 8)
STEPS = (0.15, 0.30, 0.50, 0.70, -0.20)


def normalize(z):
    return z / z.square().mean(-1, keepdims=True).clamp_min(1e-12).sqrt()


def fit_inputs(decode, excluded):
    index = json.loads((RUN / "cache-index.json").read_text())["fit"]
    refs = {tuple(k): uid for uid, k in index.items()}
    labels = {}
    for file in sorted((ROOT / "artifacts/hessian-all-v1").glob("fit-*.pt")):
        obj = torch.load(file, map_location="cpu", weights_only=True)
        labels.update(
            {refs[tuple(k)]: label for k, label in zip(obj["keys"], obj["labels"])}
        )
    uids = sorted(labels)
    max_forms = max(
        len(set(i for ids in x.values() for i in ids)) for x in labels.values()
    )
    matrices = []
    owners = []
    ids_by_target = []
    for i, uid in enumerate(uids):
        z = (
            torch.load(
                DATA / "transported" / f"{uid}.pt",
                map_location="cpu",
                weights_only=True,
            )
            .cuda()
            .reshape(252, 5120)
        )
        logits = decode(z).float()
        logits.index_fill_(-1, excluded, -torch.inf)
        pos = sorted(
            set(i for variants in labels[uid].values() for i in variants)
            - set(excluded.tolist())
        )
        assert pos
        # Per-item hard negatives include both persistent and locally strong distractors.
        top = logits.topk(40).indices
        salience = torch.zeros(logits.size(-1), device="cuda")
        salience.scatter_add_(
            0,
            top.flatten(),
            torch.arange(1, 41, device="cuda")
            .float()
            .rsqrt()
            .expand(252, -1)
            .flatten(),
        )
        salience[pos] = -torch.inf
        hard = salience.topk(NEG // 2).indices
        peak = logits.amax(0)
        peak[pos] = -torch.inf
        peak[hard] = -torch.inf
        rest = peak.topk(NEG - len(hard)).indices
        vocab = torch.cat(
            [
                hard,
                rest,
                torch.tensor(pos + [pos[0]] * (max_forms - len(pos)), device="cuda"),
            ]
        )
        matrices.append(logits[:, vocab].contiguous())
        for variants in labels[uid].values():
            ids = [NEG + pos.index(v) for v in variants if v in pos]
            assert ids
            ids_by_target.append(ids)
            owners.append(i)
    width = max(map(len, ids_by_target))
    forms = torch.tensor(
        [v + [v[0]] * (width - len(v)) for v in ids_by_target], device="cuda"
    )
    tasks = [index[u][0] for u in uids]
    counts = Counter(tasks)
    task_names = sorted(counts)
    prior = np.array([1 / (5 * counts[t]) for t in tasks], dtype=np.float32)
    owner = np.array(owners)
    base = prior[owner] / np.bincount(owner)[owner]
    weights = [base]
    for t in task_names:
        local = base * (np.array(tasks)[owner] == t)
        weights.append(0.75 * local / local.sum() + 0.25 * base)
    return (
        torch.stack(matrices, dim=1),
        torch.tensor(owners, device="cuda"),
        forms,
        torch.tensor(np.stack(weights), device="cuda", dtype=torch.float32),
        uids,
        tasks,
        prior,
        task_names,
    )


def utility(candidate, owner, form):
    best = candidate[:, owner[:, None], form].max(-1).values
    tenth = candidate[:, :, :NEG].topk(10).values[:, :, -1]
    return torch.sigmoid((best - tenth[:, owner]) / 1.0)


def fit_paths(matrix, owner, form, weights, slots):
    def reward(scores, w):
        return utility(scores, owner, form) @ w

    result = {}
    # Each expert learns the identities, token positions, and signed mixing weights.
    for expert, w in enumerate(weights):
        first_scores = torch.cat([reward(matrix[b], w) for b in slots.split(48)])
        first = slots[first_scores.argmax()].item()
        used = [first]
        strengths = [1.0]
        current = matrix[first]
        path = {1: (used.copy(), strengths.copy())}
        for k in range(2, 9):
            available = slots[
                ~torch.isin(slots // 4, torch.tensor(used, device="cuda") // 4)
            ]
            wins = []
            for alpha in STEPS:
                scores = torch.cat(
                    [
                        reward((1 - alpha) * current[None] + alpha * matrix[b], w)
                        for b in available.split(32)
                    ]
                )
                value, index = scores.max(0)
                wins.append((value.item(), alpha, available[index].item()))
            _, alpha, slot = max(wins, key=lambda row: row[0])
            current = (1 - alpha) * current + alpha * matrix[slot]
            strengths = [s * (1 - alpha) for s in strengths] + [alpha]
            used.append(slot)
            if k in KS:
                path[k] = (used.copy(), strengths.copy())
        result[expert] = path
    return result


@torch.inference_mode()
def main():
    decode, spec = make_decoder()
    excluded = torch.tensor(spec["excluded"], device="cuda")
    matrix, owner, form, weights, uids, tasks, prior, task_names = fit_inputs(
        decode, excluded
    )
    print("Fit matrix", tuple(matrix.shape), flush=True)
    paths = {
        mode: fit_paths(matrix, owner, form, weights, slots)
        for mode, slots in [
            ("same", torch.arange(0, 252, 4, device="cuda")),
            ("cross", torch.arange(252, device="cuda")),
        ]
    }
    visible = json.loads((RUN / "visible-prompts.json").read_text())
    fit_by_uid = {r["uid"]: r for r in visible["fit"]}
    test = visible["released"] + visible["fresh"]
    affinity = text_weights([fit_by_uid[u] for u in uids], test, prior)
    posterior = affinity @ np.eye(5)[[task_names.index(t) for t in tasks]]
    experts = posterior.argmax(1) + 1
    recipe_file = OUT / "learned-recipes.json"
    recipe_file.write_text(
        json.dumps(
            {
                "tasks": task_names,
                "paths": paths,
                "test_expert": {r["uid"]: int(e) for r, e in zip(test, experts)},
            },
            indent=1,
        )
    )
    outputs = {}
    for row, expert in zip(test, experts):
        uid = row["uid"]
        z = normalize(
            torch.load(
                DATA / "transported" / f"{uid}.pt",
                map_location="cpu",
                weights_only=True,
            )
            .cuda()
            .reshape(252, 5120)
        )
        names = []
        vectors = []
        for mode, expert_paths in paths.items():
            for tag, e in [("fixed", 0), ("routed", int(expert))]:
                for k, (slots, w) in expert_paths[e].items():
                    names.append(f"{mode}_{tag}_{k}")
                    vectors.append(
                        (z[slots] * torch.tensor(w, device="cuda")[:, None]).sum(0)
                    )
        logits = decode(torch.stack(vectors))
        assert torch.isfinite(logits).all()
        logits.index_fill_(-1, excluded, -torch.inf)
        top = logits.argsort(dim=-1, descending=True, stable=True)[:, :20].tolist()
        outputs[uid] = dict(zip(names, top))
    path = OUT / "learned-predictions.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(outputs, separators=(",", ":")))
    tmp.replace(path)
    print("Learned mixtures committed", len(outputs), flush=True)


if __name__ == "__main__":
    main()

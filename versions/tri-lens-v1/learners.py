"""Two trainable readouts in a common residual space. One output per frozen head."""

from collections import Counter
import torch
from binding import Binding
from implicit import Implicit
from contextual import head_mix, contextual_residual
import torch.nn.functional as F
from representation import rms


def contrasts(cases, head, gain):
    # The only vocabulary rows queried in fitting are calibration targets and decoys.
    task_n = Counter(c["task"] for c in cases)
    X = []
    ids = []
    weights = []

    def row(tokens):
        return head[tokens].float().mean(0)

    for i, c in enumerate(cases):
        labels = c["labels"]
        if "foil" in labels:
            dirs = [row(labels["y"]) - row(labels["foil"])]
        else:
            actual = {t for y in labels.values() for t in y}
            negs = sorted(
                {
                    tuple(sorted(v))
                    for b in cases
                    if b["task"] == c["task"]
                    for v in b["labels"].values()
                    if not actual.intersection(v)
                }
            )
            assert negs
            center = torch.stack([row(list(v)) for v in negs]).mean(0)
            dirs = [row(v) - center for v in labels.values()]
        for direction in dirs:
            ids.append(i)
            X.append(direction * gain)
            weights.append(1 / (len(task_n) * task_n[c["task"]] * len(dirs)))
    X = torch.stack(X)
    wt = torch.tensor(weights, device=X.device)
    assert torch.isfinite(X).all() and abs(wt.sum().item() - 1) < 0.0001
    return torch.tensor(ids, device=X.device), X, wt


def fit(name, current, heads, layer, labels, head, gain, epochs=12):
    """Equal task weights. Train only on calibration examples, with no held-out tuning."""
    torch.manual_seed(20261214)
    implicit = name == "implicit"
    if implicit:
        for a, b in zip(labels[::2], labels[1::2], strict=True):
            assert (
                a["answer"] == b["answer"]
                and a["gold"] == b["foil"]
                and b["gold"] == a["foil"]
            )
        model = Implicit(current.size(1))
    else:
        assert name in ("binding", "binding_skip")
        model = Binding(current.size(2), rank=96, skip=name == "binding_skip")
    model.to(current.device)
    ix, directions, weights = contrasts(labels, head, gain)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.002 if implicit else 0.00015, weight_decay=0.01
    )
    losses = []
    for epoch in range(epochs):
        total = 0.0
        if implicit:
            order = (
                2 * torch.randperm(len(ix) // 2)[:, None] + torch.arange(2)
            ).reshape(-1)
        else:
            order = torch.randperm(len(ix))
        for idx in order.to(current.device).split(32):
            batch = ix[idx]
            x = current[batch]
            c = heads[batch]
            pred = model(x, c, layer)
            unit = rms(pred)
            # Average the best eight margins per prompt to concentrate useful readouts.
            margin = (unit * directions[idx, None]).sum(-1)
            best = margin.topk(8, dim=-1).values.mean(-1)
            loss = F.softplus(2 - best) + 0.25 * F.softplus(1 - margin.mean(1))
            if implicit:
                # Same final answer, opposite label directions. Encourage a switch both ways.
                pair = margin.reshape(-1, 2, 64)
                # Paired prompts reverse the gold and foil directions. A high
                # average margin rewards the same heads preferring opposite
                # concepts, even though the two final answers are identical.
                relative = pair.mean(1).topk(8, dim=-1).values.mean(-1)
                loss = loss + F.softplus(2 - relative).repeat_interleave(2)
            # Preserve the frozen semantic coordinates and discourage vocabulary memorization.
            anchor = rms(0.5 * (x.index_select(1, layer) + c))
            loss = loss + 2.0 * (1 - (unit * anchor).mean((1, 2)))
            obj = (loss * weights[idx]).sum()
            opt.zero_grad(set_to_none=True)
            (obj * len(ix) / 32).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(obj.detach())
        losses.append(total)
    assert torch.isfinite(torch.tensor(losses)).all()
    return model.eval().requires_grad_(False), losses


def predict(z, raw, centered, layer, models):
    """No target, query type, answer or vocabulary scores enter the readouts."""
    current = rms(z)
    return dict(
        jpp=z,
        base=head_mix(current, raw, layer),
        context=contextual_residual(current, centered, layer),
        **{k: net(current, raw, layer) for k, net in models.items()},
    )

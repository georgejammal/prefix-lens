"""Fit one residual interaction. Keep the model, readout maps and head order frozen."""

from collections import Counter
import torch
import torch.nn.functional as F

from .reader import PrefixInteraction, rms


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


def fit(h, c, cases, head, gain):
    """h and c are normalized, ordered [calibration cases, heads, width]."""
    torch.manual_seed(20261214)
    model = PrefixInteraction(h.size(2)).to(h.device)
    indices, directions, weights = contrasts(cases, head.detach(), gain.detach())
    opt = torch.optim.AdamW(model.parameters(), lr=0.00015, weight_decay=0.01)
    for epoch in range(12):
        total = 0.0
        order = torch.randperm(len(indices)).to(h.device)
        for idx in order.split(32):
            selected = indices[idx]
            x, y = h[selected], c[selected]
            unit = rms(model(x, y))
            # Drive the best eight heads toward the right concept, but include
            # a smaller term for the full bank and penalize drift from the mean.
            margins = (unit * directions[idx, None]).sum(-1)
            best = margins.topk(8, dim=-1).values.mean(-1)
            loss = F.softplus(2 - best) + 0.25 * F.softplus(1 - margins.mean(1))
            anchor = rms(0.5 * (x + y))
            loss += 2.0 * (1 - (unit * anchor).mean((1, 2)))
            obj = (loss * weights[idx]).sum()
            opt.zero_grad(set_to_none=True)
            (obj * len(indices) / 32).backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            total += obj.item()
        print(f"epoch {epoch + 1:02d}  objective {total:.6f}", flush=True)
    return model.eval()

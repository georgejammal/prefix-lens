"""Score a fractional weakening along each released, pre-final-norm J++ token direction."""

import torch
import torch.nn.functional as F


# Compare a head, its downstream neuron and the combined signal under the original
# single-score rule.


def direction_scores(hidden, gradient, unembedding_rows, jacobian):
    directions = F.normalize(unembedding_rows @ jacobian, dim=1)
    active = F.linear(hidden, directions).clamp_min_(0)
    return active * F.linear(gradient, directions)


def ranked_targets(scores, excluded, owners, tokens):
    """Paper's strict-greater ranks, exact top ten with vocabulary-order tie breaks, raw peaks."""
    if not torch.isfinite(scores).all():
        raise FloatingPointError("nonfinite vocabulary scores")
    scores.index_fill_(1, excluded, -torch.inf)
    top, ids = scores.topk(11, dim=1)
    # Resolve every tie within the returned lists and at either cutoff deterministically.
    tied = (top[:, :-1] == top[:, 1:]).any(dim=1)
    if tied.any():
        ids[tied] = scores[tied].argsort(dim=1, descending=True, stable=True)[:, :11]
    best = scores[owners[:, None], tokens].max(-1).values
    ranks = 1 + (top[owners, :10] > best[:, None]).sum(1)
    if (top[:, 0] == top[:, 10]).any():
        flat = (scores == top[:, :1]) | scores.isneginf()
        ranks.masked_fill_(flat.all(dim=1)[owners], 11)
        ids[flat.all(dim=1)] = -1
    return ranks.byte(), ids[:, :10], best

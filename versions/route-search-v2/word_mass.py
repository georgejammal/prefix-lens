"""Pool evidence across capitalization and leading-space variants, without
using the grading aliases. Choose the strongest token within each spelling."""

import torch


def pool(scores, groups, mask, tau):
    if tau == 0:
        return scores
    s = scores.index_fill(1, mask, -torch.inf)
    # Reduce all token variants into the first canonical ID for each decoded form.
    index = groups[None].expand(len(s), -1)
    high = torch.full_like(s, -torch.inf)
    high.scatter_reduce_(1, index, s, reduce="amax", include_self=True)
    centered = s - high.gather(1, index)
    centered.nan_to_num_(nan=-torch.inf, neginf=-torch.inf)
    mass = torch.zeros_like(s)
    mass.scatter_add_(1, index, (centered / tau).exp())
    # A group gets a constant bonus. Its top representative keeps the highest
    # individual score and the group maximum becomes its log-sum-exp.
    bonus = mass.clamp_min_(1).log_().mul_(tau)
    return s + bonus.gather(1, index)

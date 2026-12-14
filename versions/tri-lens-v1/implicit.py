"""Implicit Concept reader trained on paired prompts, evaluated one prompt at a time."""

import torch
from torch import nn


class Implicit(nn.Module):
    """Learn 64 projections over depths and heads anchored to the original mixtures."""

    def __init__(self, n):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros((64, n + 64)))

    def forward(self, current, heads, layer):
        base = 0.5 * (current.index_select(1, layer) + heads)
        # One row of coefficients per readout, shared across prompts. A zero
        # matrix gives exactly the head mix, before learning from matched pairs.
        return base + self.weight @ torch.cat((current, heads), dim=1)

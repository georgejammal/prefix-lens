"""Standalone and residual Binding readers."""

import torch
from torch import nn


class Binding(nn.Module):
    """One shared bilinear interaction across the 64 selected layer/head pairs.

    current is [batch, layers, width] and heads is [batch, 64, width].
    The caller transports and RMS-normalizes each stream before this step.
    layer[k] is the block associated with head k. Multiple heads can share it.
    """

    def __init__(self, d, rank=96, skip=False):
        super().__init__()
        self.skip = skip
        self.left = nn.Linear(d, rank, bias=False)
        self.right = nn.Linear(d, rank, bias=False)
        self.out = nn.Linear(rank, d, bias=False)
        if skip:
            # The residual variant starts exactly at the original head mix.
            nn.init.zeros_(self.out.weight)

    def forward(self, current, heads, layer):
        x = current.index_select(1, layer)
        # Factorizing the interaction needs 3 * rank * width parameters. No
        # vocabulary projection or target information is needed to form it.
        interaction = self.out(self.left(x) * self.right(heads))
        if self.skip:
            return 0.5 * (x + heads) + interaction
        return interaction

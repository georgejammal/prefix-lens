"""One-scalar hybrid of J++ and a norm-matched affine or identity direction."""

import torch
from hlens.device import gpu_transfer


class HybridReadout:
    def __init__(self, jpp, tuned, direction, beta):
        self.jpp, self.tuned, self.direction, self.beta = jpp, tuned, direction, beta
        self.source_layers = jpp.source_layers

    def move_parameters_to_device(self, device):
        self.jpp.move_parameters_to_device(device)
        self.tuned.move_parameters_to_device(device)

    def transport(self, h, l):
        u = self.jpp.transport(h, l)
        if self.beta == 0:
            return u
        if self.direction == "identity":
            v = h
        else:
            v = gpu_transfer(self.tuned.transport(h, l), h.device)
            if self.direction == "increment":
                v = v - h
        return u + self.beta * u.norm(dim=-1, keepdim=True) * v / v.norm(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)

"""Second-order transports over a calibrated subspace of residual directions."""

import torch


class CenteredReadout:
    def __init__(self, anchor, means):
        self.anchor = anchor
        self.source_layers = anchor.source_layers
        self.means = means

    def move_parameters_to_device(self, device):
        self.anchor.move_parameters_to_device(device)
        self.means = {k: v.to(device) for k, v in self.means.items()}

    def transport(self, residual, layer):
        return self.anchor.transport(residual - self.means[layer], layer)


class ProjectedHReadout:
    """Tensor[l][a,b,:] is Ecal D²G[e_a,e_b], with no factor of one half."""

    def __init__(self, anchor, means, bases, tensors, coefficient, thresholds=None):
        self.anchor, self.source_layers = anchor, anchor.source_layers
        self.means, self.bases, self.tensors = means, bases, tensors
        self.coefficient, self.thresholds = coefficient, thresholds

    def move_parameters_to_device(self, device):
        self.anchor.move_parameters_to_device(device)
        self.means = {k: v.to(device) for k, v in self.means.items()}
        self.bases = {k: v.to(device) for k, v in self.bases.items()}
        self.tensors = {k: v.to(device) for k, v in self.tensors.items()}

    def correction(self, delta, layer):
        if self.thresholds is not None:
            delta = delta * (
                self.thresholds[layer]
                / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            ).clamp(max=1)
        z = delta @ self.bases[layer]
        return torch.einsum("...a,...b,abn->...n", z, z, self.tensors[layer]) * 0.5

    def transport(self, residual, layer):
        anchor = self.anchor.transport(residual, layer)
        if not self.coefficient:
            return anchor
        return anchor + self.coefficient * self.correction(
            residual - self.means[layer], layer
        )

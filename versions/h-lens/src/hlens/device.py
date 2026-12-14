"""Explicit host-staged transfers for PCIe GPU pairs without a reliable peer path."""

from contextlib import contextmanager
from unittest.mock import patch
import torch


def gpu_transfer(tensor, device):
    dest = (
        torch.device("cuda", device)
        if isinstance(device, int)
        else torch.device(device)
    )
    src = tensor.device
    if src.type == "cuda" and dest.type == "cuda":
        dest_index = torch.cuda.current_device() if dest.index is None else dest.index
        if src.index != dest_index:
            return tensor.to("cpu", non_blocking=False).to(dest, non_blocking=False)
    return tensor.to(dest)


@contextmanager
def staged_dispatch():
    from accelerate import hooks
    from accelerate.utils import operations

    original = operations.send_to_device

    def transfer(value, device, non_blocking=False, skip_keys=None):
        if torch.is_tensor(value) and value.device.type == "cuda":
            return gpu_transfer(value, device)
        return original(value, device, non_blocking=non_blocking, skip_keys=skip_keys)

    with (
        patch.object(operations, "send_to_device", transfer),
        patch.object(hooks, "send_to_device", transfer),
    ):
        yield


class ShardedJacobian:
    """Allocate each released matrix on the same card as its captured source residual."""

    def __init__(self, weights, devices):
        self.matrices = {l: gpu_transfer(w, devices[l]) for l, w in weights.items()}
        self.source_layers = sorted(self.matrices)

    def move_parameters_to_device(self, device):
        pass

    def transport(self, h, layer):
        return h @ gpu_transfer(self.matrices[layer], h.device).T

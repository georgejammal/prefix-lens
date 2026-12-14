"""Reproduce the seeded prefix sweep while reusing length-independent draws."""

import hashlib

import numpy as np
import torch
from capture_prefix import DEPTHS


class PrefixRecipes:
    def __init__(self, uid, device):
        self.seed = int.from_bytes(
            hashlib.sha256(("prefix-v1/" + uid).encode()).digest()[:8], "little"
        )
        self.device = device
        self.cached = {}

    def reuse(self, rng, key, sample):
        # Exact PCG64 state matters because changing the sequence length can
        # change how many raw random words an integer draw consumes.
        before = rng.bit_generator.state
        previous = self.cached.get(key)
        if previous is not None and previous[0] == before:
            rng.bit_generator.state = previous[1]
            return previous[2]
        tensor = torch.as_tensor(sample(), device=self.device)
        self.cached[key] = (before, rng.bit_generator.state, tensor)
        return tensor

    def for_length(self, length):
        if length < 2:
            return {}
        rng = np.random.default_rng(self.seed)
        result = {}
        for k in (2, 3, 4, 8):

            def depths(k=k):
                return np.stack(
                    [rng.choice(len(DEPTHS), k, replace=False) for _ in range(1024)]
                )

            def weights(k=k):
                w = rng.dirichlet(np.ones(k), size=1024).astype("float32")
                w[::3] = 1 / k
                return w

            layer = self.reuse(rng, ("layer", k), depths)
            token = rng.integers(0, length - 1, (1024, k))
            token[:, 0] = length - 1
            if length > 6:
                token[:, 1] = rng.integers(0, length - 5, 1024)
            weight = self.reuse(rng, ("weight", k), weights)
            result[k] = layer, torch.as_tensor(token, device=self.device), weight
        return result

"""Check that the standalone reader matches the paired collector on tiny CPU models."""

import torch

from engine import Engine
from lens.reader import FeatureBank, PrefixInteraction, PrefixLens
from tiny import fixture
from workspace_lens.tests.tiny_qwen import wrap_tiny_qwen3_5


def hybrid_fixture():
    # Nine blocks leave eight maps and two usable full-attention layers.
    e = Engine.__new__(Engine)
    e.m = wrap_tiny_qwen3_5(num_layers=9)
    e.kind = "qwen"
    e.device = torch.device("cpu")
    e.n = len(e.m.layers) - 1
    e.maps = {j: torch.eye(e.m.d_model) for j in range(e.n)}
    e.configure([(j, h) for j in (2, 5) for h in range(4)])
    e.interaction = PrefixInteraction(e.m.d_model)
    e.masks = {"general": torch.tensor([0])}
    return e


@torch.no_grad()
def check(engine):
    # Exercise the learned path as well as the direct average.
    engine.interaction.out.weight.normal_(0, 0.01)
    reader = PrefixLens(
        FeatureBank(engine.m, engine.maps, engine.order), engine.interaction
    )
    for ids in ([1, 2], [4, 5, 6, 7, 8]):
        (_, expected), _ = engine.readout(ids)
        actual, _ = reader.read(torch.tensor([ids]), engine.masks["general"])
        assert actual.shape[0] == engine.n and actual[:, 0].isneginf().all()
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    print(engine.kind, "matched")


if __name__ == "__main__":
    for make in (lambda: fixture(False), lambda: fixture(True), hybrid_fixture):
        check(make())

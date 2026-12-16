from tiny import fixture
from flip import forward, make_pairs
import torch

assert len(make_pairs()) == 66
with torch.no_grad():
    for gemma in [True, False]:
        e = fixture(gemma)
        one = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
        two = [11, 12, 13, 17, 15, 16, 14, 18, 19, 20, 21]
        sham = forward(e, [one, one], 3, 9, [3, 6], 1, [[1], [2]])["outputs"]
        assert all(t == sham["base"] for t in sham.values())
        r = forward(e, [one, two], 3, 9, [3, 6], 1, [[1], [2]])["outputs"]
        assert r["base"]["ranks"][0] == sham["base"]["ranks"][0]
        assert r["base"] != r["all_first"]
        assert r["base"] != r["heads"]
        print(e.kind, "intervention checks passed")

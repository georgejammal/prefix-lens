from tiny import fixture
from suppress import observe
from engine import scores

for g in [True, False]:
    e = fixture(g)
    ids = [11, 12, 13, 14, 15]
    x = observe(e, ids, 3, [2, 3])
    for p in range(3):
        (a, b), _ = e.readout(ids[: 3 + p])
        for key, z in zip(["J++", "Prefix"], [a, b]):
            t = scores(z, [[2, 3]])[:, 0]
            print(key, t, x[key][p])
            assert (t - x[key][p]).abs().max() <= 1

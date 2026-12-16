from tiny import fixture
from role_patch import past_writes, plans, ask
import torch

for g in [True, False]:
    e = fixture(g)
    a, b = [13, 14, 6, 7], [17, 18, 19, 6, 7]
    v, w = [past_writes(e, x, 2) for x in [a, b]]
    # Reusing a source as its own donor must exactly reproduce the sham.
    template = [13, 14, 6, 7, 8, 9, 10]
    out = ask(e, template, (2, 4), plans(e, v, v, 43), [[1], [2], [3]])
    assert all(s == out["base"] for s in out.values())
    # Check that a future query never enters the intervention.
    later = past_writes(e, template, 5)
    for j in v:
        assert torch.allclose(later[j][:2], v[j], atol=0.003, rtol=0.02)
    real = ask(e, template, (2, 4), plans(e, v, w, 43), [[1], [2], [3]])
    print(e.kind, real["base"], real["selected"])
    assert real["base"] == out["base"]

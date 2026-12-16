import torch
from tiny import fixture
from swaps import clamp, choose_sites, patch

torch.manual_seed(41)
for g in [False, True]:
    e = fixture(g)
    ids = [1, 2, 3, 4, 5]
    (a, b), last = e.readout(ids, retain=True)
    s, h = choose_sites(e, [6, 7], [1, 1], len(ids), 123)
    s["empty"] = {}
    result = patch(e, ids, s, 6, 7, [72], [73])
    assert result["empty"]["sham"] == result["empty"]["grid"]["1.0"]
    assert result["dense"]["sites"] == 8
    print(e.kind, {k: v["sites"] for k, v in result.items()})
A = torch.randn(16, 2)
A[:, 1] = A[:, 0] + 0.5 * A[:, 1]
P = torch.linalg.pinv(A)
raw = torch.randn(2, 4, 16)
dest = 3 * (raw @ P.T).flip(-1)
x = clamp(raw, A, P, dest, torch.ones(2, 4, 1, dtype=torch.bool))
torch.testing.assert_close(x @ P.T, dest)
torch.testing.assert_close(x - (x @ P.T) @ A.T, raw - (raw @ P.T) @ A.T)
print("Swap checks passed")

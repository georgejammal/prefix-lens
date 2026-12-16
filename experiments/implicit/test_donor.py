from donor import transplant
from tiny import fixture
from engine import torch

for g in [True, False]:
    e = fixture(g)

    def run(ids):
        e.readout(ids, retain=True)
        return dict(
            ids=ids,
            trial=dict(name=str(ids)),
            origin=[5],
            other=[6],
            ranks=[1, 2],
            clean=None,
            past={
                j: torch.einsum("ht,htd->hd", w[:, :-1], v[:, :-1])
                for j, (w, v, _, _) in e.contrib.items()
            },
        )

    a = run([1, 2, 3, 4])
    b = run([7, 8, 9, 10, 4])
    r = transplant(e, a, a, 1)
    assert all(m == r["sham"] for d in r["edits"].values() for m in d.values())
    t = transplant(e, a, b, 1)
    print(e.kind, t["sham"], t["edits"]["frozen"]["1.0"])
    assert t["sham"] != t["edits"]["frozen"]["1.0"]

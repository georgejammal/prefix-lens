import tarfile, io
import numpy as np, pandas as pd

with tarfile.open("work/lens-ideas/component-ranks.tar") as t:
    df = pd.read_csv(t.extractfile("targets.csv"))
    fit = df["split"].eq("fit").to_numpy()
    f = df[fit].reset_index(drop=True)
    hit = np.stack(
        [
            np.load(io.BytesIO(t.extractfile(f"ranks-{l:02d}.npz").read()))["ranks"][
                :9, fit
            ]
            <= 10
            for l in range(63)
        ]
    )


def weights(frame):
    nt = frame.task.nunique()
    return (
        1
        / (
            nt
            * frame.groupby("task")["item"].transform("nunique")
            * frame.groupby(["task", "item"]).intermediate.transform("size")
        )
    ).to_numpy()


w = weights(f)
print("fit", len(f), len(f[["task", "item"]].drop_duplicates()), w.sum())
summ = lambda a: round(100 * (a @ w), 2)
for sets in [[0], [0, 4], [0, 2], [0, 2, 4], [0, 6, 7], list(range(9))]:
    print(sets, summ(hit[:, sets].any(axis=(0, 1))))
print("by task")
for task, g in f.groupby("task"):
    ix = g.index
    a = hit[:, :, ix]
    print(
        task,
        np.round(
            100
            * np.array([a[:, 0].any(0) @ weights(g), a.any(axis=(0, 1)) @ weights(g)]),
            2,
        ),
    )
# Label-free alternating schedule, defined by repeating Qwen's three linear-attention blocks + one full-attention block.
for seq in [[0, 0, 0, 2], [0, 2, 0, 2], [0, 2, 4, 0], [0, 6, 7, 0]]:
    print("periodic", seq, summ(hit[np.arange(63), np.resize(seq, 63)].any(0)))

import tarfile, io
import numpy as np, pandas as pd

with tarfile.open("work/lens-ideas/component-ranks.tar") as t:
    df = pd.read_csv(t.extractfile("targets.csv"))
    fit = df["split"].eq("fit").to_numpy()
    f = df[fit].reset_index(drop=True)
    r = np.stack(
        [
            np.load(io.BytesIO(t.extractfile(f"ranks-{l:02d}.npz").read()))["ranks"][
                :, fit
            ]
            for l in range(63)
        ]
    )


def weights(d):
    return (
        1
        / (
            d.task.nunique()
            * d.groupby("task")["item"].transform("nunique")
            * d.groupby(["task", "item"]).intermediate.transform("size")
        )
    ).to_numpy()


q = [(10, 0, 0)] + [(i, j, 10 - i - j) for i in range(10) for j in range(11 - i)]
c = np.stack(
    [((r[:, 0] <= a) | (r[:, 2] <= b) | (r[:, 4] <= m)).any(0) for a, b, m in q]
)


def report(y):
    return round(100 * (y @ weights(f)), 3)


best = (c @ weights(f)).argmax()
print("best fit quotas pre-fill", q[best], report(c[best]))
for m in [(6, 2, 2), (5, 3, 2), (4, 3, 3), (8, 1, 1)]:
    print("specific", m, report(c[q.index(m)]))
out = np.zeros(len(f), bool)
for task in f.task.unique():
    test = f.task.to_numpy() == task
    j = (c[:, ~test] @ weights(f[~test])).argmax()
    out[test] = c[j, test]
print("leave-task-out pooled", report(out))

"""Keep proposal screening on the grade-filtered 20% split, with separate frozen verification."""

from pathlib import Path
from collections import Counter
import numpy as np, json, csv, sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "outputs"
OUT = BASE / HERE.name
TASKS = ["multihop", "multilingual", "typo", "association", "poetry"]
CONTROL = "map/only/state"
RAW = "raw/only/state"


def save(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


class Study:
    def __init__(self, kind, waves):
        self.kind = kind
        folder = OUT / kind
        self.split = "dev" if waves[0].startswith("dev") else "test"
        self.cases = json.loads((folder / "manifest.json").read_text())[self.split]
        self.n = 31 if kind == "olmo" else 33
        self.P = len(self.cases)
        self.tasks = np.array([c["task"] for c in self.cases])
        self.index = np.repeat(
            np.arange(self.P), [len(c["labels"]) for c in self.cases]
        )
        sizes = Counter(self.tasks)
        assert set(sizes) == set(TASKS)
        self.names = []
        groups = []
        self.cos = []
        for wave in waves:
            assert wave.startswith("dev") == (self.split == "dev")
            samples = []
            for i, c in enumerate(self.cases):
                with np.load(folder / wave / f"{i:03d}.npz") as z:
                    assert (
                        int(z["index"]) == i
                        and z["item"].item() == c["item"]
                        and z["task"].item() == c["task"]
                    )
                    assert list(z["targets"]) == list(c["labels"])
                    if not i:
                        names = z["names"].tolist()
                        sig = z["signature"].item()
                    assert z["names"].tolist() == names and z["signature"].item() == sig
                    ranks = z["ranks"]
                    assert (
                        ranks.shape == (len(names), self.n, len(c["labels"]))
                        and ranks.min() >= 1
                    )
                    samples.append(ranks)
                    self.cos.append(z["min_cos"])
            self.names += names
            groups.append(np.concatenate(samples, axis=2))
        assert len(set(self.names)) == len(self.names)
        self.R = np.concatenate(groups, axis=0)
        self.counts = np.bincount(self.index)
        self.matrix = np.zeros((len(self.index), len(TASKS)))
        for j, t in enumerate(TASKS):
            self.matrix[:, j] = (
                (self.tasks[self.index] == t) / self.counts[self.index] / sizes[t]
            )
        assert np.allclose(self.matrix.sum(0), 1)
        self.w = self.matrix.mean(1)
        self.generic = (self.w + 0.5 / self.P / self.counts[self.index]) / 1.5
        self.k = {name: j for j, name in enumerate(self.names)}
        print(
            kind,
            self.split,
            self.P,
            len(self.index),
            len(self.names),
            sizes,
            "mincos",
            np.min(self.cos, 0),
        )

    def description(self, name, rank, projections):
        hits = rank <= 10
        task = 100 * hits @ self.matrix
        return dict(
            model=self.kind,
            method=name,
            budget=projections,
            macro=task.mean(),
            **dict(zip(TASKS, task)),
            hits=hits.sum(),
            targets=len(hits),
            prompts=self.P,
            mrr=100 * (1 / rank) @ self.w,
            score=100
            * ((0.75 * hits + 0.25 * np.minimum(1, 10 / rank)) @ self.generic),
        )

    def summarize(self):
        assert self.split == "dev"
        best = self.R.min(1)
        mix = np.minimum(best, best[self.k[CONTROL]])
        rows = []
        for k, name in enumerate(self.names):
            rows.append(self.description(name, best[k], self.n))
            if name != CONTROL:
                rows.append(
                    self.description(CONTROL + " + " + name, mix[k], self.n * 2)
                )
        dest = f"{self.kind}-screen.csv"
        save(dest, sorted(rows, key=lambda d: -d["score"]))
        for budget in [self.n, self.n * 2]:
            part = [r for r in rows if r["budget"] == budget]
            top = sorted(part, key=lambda r: -r["score"])
            print("project", budget, "top runners by coverage with rank tiebreaker")
            for r in top[:7]:
                print(
                    r["method"], *[round(r[k], 2) for k in ("macro", "score", *TASKS)]
                )
        for name in (CONTROL, RAW):
            r = next(d for d in rows if d["method"] == name)
            print("CONTROL", name, round(r["macro"], 3))
        return rows


if __name__ == "__main__":
    for k in ["olmo", "gemma"]:
        folder = OUT / k
        waves = sys.argv[1:] or ["dev1"]
        if not (folder / "manifest.json").is_file():
            continue
        need = len(json.loads((folder / "manifest.json").read_text())["dev"])
        counts = [len(list((folder / w).glob("???.npz"))) for w in waves]
        if min(counts) != need:
            print(k, counts, "need", need)
            continue
        Study(k, waves).summarize()

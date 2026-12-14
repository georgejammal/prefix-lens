"""Compare released-seed J++ and the first 32/63/64 Prefix Lens pairs before evaluating the new selector."""

from report import OUT, DEST, np, json, TASKS, write


def reference(model):
    folder = OUT / "figure1-all-v1" / model
    cohort = json.loads((folder / "cohort.json").read_text())
    ranks = np.load(folder / "Jpp.npz")["ranks"]
    n = ranks.shape[1]
    cut = 0
    scores = {k: [] for k in TASKS}
    for i, (c, ids, answers) in enumerate(
        zip(cohort["cases"], cohort["ids"], cohort["targets"])
    ):
        with np.load(OUT / "kv-block-v1" / model / "prompts" / f"{i:03d}.npz") as z:
            assert c["item"] == str(z["item"]) and z["targets"].tolist() == list(
                answers
            )
            assert ids == list(z["ids"].ravel()) and z["names"][0] == "isolated"
            j = ranks[cut : cut + len(answers)]
            cut += len(answers)
            p = z["ranks"][0]
            r = [
                j[:, np.linspace(0, n - 1, 31, dtype=int)].min(1),
                j.min(1),
                *(p[:k].min(0) for k in (32, 63, 64, 1000)),
            ]
            scores[c["task"]].append((np.stack(r) <= 10).mean(1))
    assert cut == len(ranks)
    means = np.stack([np.mean(scores[t], axis=0) * 100 for t in TASKS])
    labels = ["J++-31", "J++-all", "Prefix-32", "Prefix-63", "Prefix-64", "Prefix-1000"]
    rows = []
    for i, k in enumerate(labels):
        rows.append(
            dict(
                model=model,
                arm=k,
                macro=means[:, i].mean(),
                **dict(zip(TASKS, means[:, i])),
            )
        )
        print(model, k, round(rows[-1]["macro"], 2))
    return rows


if __name__ == "__main__":
    write(DEST / "reference.csv", reference("olmo") + reference("qwen"))
